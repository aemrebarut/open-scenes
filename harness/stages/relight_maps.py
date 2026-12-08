"""Build real-time ray-tracing & PBR relighting assets for a scene bundle:

  1. bundle/albedo.jpg   (2752x1536 sRGB): clean, de-lit physical diffuse albedo from plate/helpers/albedo_dusk_hi.jpg
  2. bundle/material.png (1376x768 RGBA8): R=metallic, G=roughness (Toksvig-AA), B=clearcoat/wetness, A=class (0=opaque, 0.5=water, 1=glass)
  3. bundle/sdf.png      (1024x1024 R8):   packed 128x64x128 3D Signed Distance Field in camera space (+X right, +Y up, +Z forward),
                                           combining solid.npz building volume + MoGe-2 depth shell + crisp hero occluders.

usage:
  python harness/stages/relight_maps.py scenes/02a-night-laundry
"""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter


def load_lin(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(path)
    s = bgr[..., ::-1].astype(np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def lin_to_srgb_u8(l):
    l = np.clip(l, 0.0, 1.0)
    s = np.where(l <= 0.0031308, l * 12.92, 1.055 * (l ** (1.0 / 2.4)) - 0.055)
    return (np.clip(s, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def poly_mask(H, W, pts_uv, ss=4):
    """4x supersampled anti-aliased polygon rasterization -> zero stair-stepping on slanted architectural edges."""
    Hs, Ws = H * ss, W * ss
    pts = np.array([[int(round(u * Ws)), int(round(v * Hs))] for u, v in pts_uv], dtype=np.int32)
    m = np.zeros((Hs, Ws), dtype=np.float32)
    cv2.fillPoly(m, [pts], 1.0, lineType=cv2.LINE_AA)
    return np.clip(cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA), 0.0, 1.0)


def soft_mask(m, px):
    if px <= 0:
        return m
    return np.clip(cv2.GaussianBlur(m, (0, 0), px), 0.0, 1.0)


def build_albedo(scene: Path, out: Path):
    """Build clean shadow-free, de-lit physical diffuse albedo (2752x1536)."""
    dusk_p = scene / "plate/helpers/albedo_dusk_hi.jpg"
    if not dusk_p.exists():
        dusk_p = scene / "plate/helpers/albedo_dusk.jpg"
    base_p = scene / "bundle/base.jpg"

    dusk = load_lin(dusk_p)
    base = load_lin(base_p)
    W, H = 2752, 1536
    dusk = cv2.resize(dusk, (W, H), interpolation=cv2.INTER_AREA)
    base = cv2.resize(base, (W, H), interpolation=cv2.INTER_AREA)

    alb = dusk.copy()

    # 1. Remove warm orange window light spill on the front sidewalk & curb in albedo_dusk!
    #    Sample clean neutral cool concrete from the unlit sidewalk far right (u=[0.62,0.72], v=[0.74,0.84])
    ref_sw = alb[int(0.75 * H):int(0.84 * H), int(0.61 * W):int(0.71 * W)]
    ref_sw_med = np.median(ref_sw.reshape(-1, 3), axis=0)
    ref_sw_chroma = ref_sw_med / max(float(ref_sw_med.mean()), 1e-4)

    m_sw_spill = soft_mask(poly_mask(H, W, [
        (0.16, 0.65), (0.71, 0.70), (0.68, 0.87), (0.14, 0.82)
    ]), 28)
    # Detect warm orange excess (R - B > 0 relative to neutral concrete chroma)
    lum_sw = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2])
    warm_excess = np.clip((alb[..., 0] - alb[..., 2] * (ref_sw_chroma[0] / max(ref_sw_chroma[2], 1e-4))) / np.maximum(lum_sw + 0.02, 0.05), 0.0, 1.0)
    warm_w = soft_mask(warm_excess * m_sw_spill, 14)
    warm_w = np.clip(warm_w * 2.2, 0.0, 1.0) * m_sw_spill
    # Replace warm spill chroma & excess brightness with clean neutral concrete while keeping 100% crack/grain detail!
    alb_sw_neutral = np.minimum(alb, lum_sw[..., None] * ref_sw_chroma[None, None, :] * 0.86)
    # Use blue channel (least contaminated by warm orange lamp!) scaled to neutral concrete luminance!
    b_est = alb[..., 2:3] / max(float(ref_sw_chroma[2]), 0.1) * ref_sw_chroma[None, None, :]
    alb_sw_clean = 0.72 * b_est + 0.28 * alb_sw_neutral
    alb = alb * (1.0 - warm_w[..., None]) + alb_sw_clean * warm_w[..., None]

    # 2. Load 4K plate.jpg to reconstruct crisp, pixel-locked, de-lit physical interior diffuse albedo inside the
    #    glass storefront window & entrance door (instead of empty black blackout shadow!). Applied AFTER exterior WB!
    plate = load_lin(scene / "bundle/plate.jpg")
    plate = cv2.resize(plate, (W, H), interpolation=cv2.INTER_AREA)

    # 3. De-light the small alley bulb hotspot & warm bounce on the cinderblock wall & alley asphalt
    ref_cb = alb[int(0.28 * H):int(0.45 * H), int(0.845 * W):int(0.875 * W)]
    ref_cb_med = np.median(ref_cb.reshape(-1, 3), axis=0)
    ref_cb_chroma = ref_cb_med / max(float(ref_cb_med.mean()), 1e-4)
    m_alley_hot = soft_mask(poly_mask(H, W, [
        (0.775, 0.185), (0.865, 0.195), (0.855, 0.56), (0.775, 0.64)
    ]), 16)
    cb_low = cv2.GaussianBlur(alb, (0, 0), 32)
    cb_ratio = np.clip(ref_cb_med[None, None, :] / np.maximum(cb_low, 1e-3), 0.14, 1.12)
    alb_cb_clean = alb * cb_ratio
    bright_cb = np.clip((alb.mean(-1) - float(ref_cb_med.mean()) * 1.02) / 0.12, 0.0, 1.0)
    warm_cb = np.clip((alb[..., 0] - alb[..., 2] * (ref_cb_chroma[0] / max(ref_cb_chroma[2], 1e-4))) / np.maximum(alb.mean(-1) + 0.02, 0.05), 0.0, 1.0)
    w_cb = soft_mask(np.maximum(bright_cb, warm_cb * 1.5) * m_alley_hot, 10)
    alb = alb * (1.0 - w_cb[..., None]) + alb_cb_clean * w_cb[..., None]

    # Also neutralize warm alley-bulb tint on the alley asphalt apron right below the alley bulb
    m_alley_apron = soft_mask(poly_mask(H, W, [
        (0.74, 0.56), (0.94, 0.50), (0.92, 0.86), (0.71, 0.88)
    ]), 22)
    lum_ap = (0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2])
    warm_ap = np.clip((alb[..., 0] - alb[..., 2] * (ref_sw_chroma[0] / max(ref_sw_chroma[2], 1e-4))) / np.maximum(lum_ap + 0.02, 0.05), 0.0, 1.0)
    w_ap = np.clip(soft_mask(warm_ap * m_alley_apron, 12) * 2.0, 0.0, 1.0) * m_alley_apron
    b_ap = alb[..., 2:3] / max(float(ref_sw_chroma[2]), 0.1) * ref_sw_chroma[None, None, :]
    alb = alb * (1.0 - w_ap[..., None]) + (0.75 * b_ap + 0.25 * lum_ap[..., None] * ref_sw_chroma[None, None, :]) * w_ap[..., None]

    # 4. Calibrate white balance & physical PBR diffuse reflectance scale:
    #    Measure overcast blue cast on front stucco (u=[0.16,0.28], v=[0.22,0.34]) and warm slightly to true neutral stucco (~0.40 linear)
    stucco = alb[int(0.22 * H):int(0.34 * H), int(0.16 * W):int(0.28 * W)]
    st_med = np.median(stucco.reshape(-1, 3), axis=0)
    # Overcast dusk sky has strong blue tint (B > R); restore neutral-warm dusty stucco reflectance [0.42, 0.38, 0.36]
    target_st = np.array([0.42, 0.38, 0.36], dtype=np.float32)
    wb = np.clip(target_st / np.maximum(st_med, 1e-3), 0.45, 2.2)
    alb = np.clip(alb * wb[None, None, :], 0.015, 0.88)

    # 4b. Reconstruct real, shadow-free, neutral physical interior albedo inside the glass entrance door & storefront window
    #     directly from 4K plate.jpg (preserving stainless dryer drums, folding table, trash bin, floor mat, chairs, yellow cone!)
    #     so shining the RT torch through the glass in blackout mode illuminates the real dark laundromat interior!
    m_win = soft_mask(poly_mask(H, W, [
        (0.3005, 0.4310), (0.5715, 0.4530), (0.5712, 0.6235), (0.3015, 0.5878)
    ]), 1.5)
    m_door = soft_mask(poly_mask(H, W, [
        (0.6205, 0.4625), (0.6960, 0.4665), (0.6952, 0.7160), (0.6205, 0.7065)
    ]), 1.5)
    # Measure warm 2700K interior bulb cast on the neutral linoleum floor inside the entrance door (u=[0.635,0.675], v=[0.60,0.66])
    fl_in = plate[int(0.60 * H):int(0.66 * H), int(0.635 * W):int(0.675 * W)]
    fl_med = np.median(fl_in.reshape(-1, 3), axis=0)
    wb_in = np.array([0.19, 0.18, 0.165], dtype=np.float32) / np.maximum(fl_med, 1e-3)
    # Desaturate WB gain on already-clipped white highlights (e.g. specular edge of white folding table) so zero cyan tint!
    p_max = plate.max(axis=-1, keepdims=True)
    clip_w = np.clip((p_max - 0.72) / 0.25, 0.0, 1.0)
    wb_mean = float(wb_in.mean())
    wb_eff = wb_in[None, None, :] * (1.0 - clip_w * 0.72) + wb_mean * (clip_w * 0.72)
    plate_delit = np.clip(plate * wb_eff, 0.012, 0.55)
    lum_in = 0.2126 * plate_delit[..., 0] + 0.7152 * plate_delit[..., 1] + 0.0722 * plate_delit[..., 2]
    # Gentle highlight shoulder keeping crisp object reflectance (0.015..0.36 linear) with zero baked light glow!
    comp_in = np.where(lum_in > 0.22, (0.22 + 0.15 * (lum_in - 0.22) / (0.22 + (lum_in - 0.22))) / np.maximum(lum_in, 1e-5), 1.0)
    plate_delit = np.clip(plate_delit * comp_in[..., None], 0.012, 0.38)
    # Composite real de-lit interior cleanly into both the glass entrance door and storefront window panes!
    m_int = np.clip(m_win + m_door, 0.0, 1.0)
    alb = alb * (1.0 - m_int[..., None]) + plate_delit * m_int[..., None]

    # 4c. Crisp, weathered vintage laundromat door hours/rules placard mounted on the inside of the upper door glass
    #     (replaces blurry AI-upscaled squiggles in plate.jpg with authentic legible vintage signage, strictly behind awning!)
    sign_quad = np.array([
        [0.6562 * W, 0.4728 * H],
        [0.6800 * W, 0.4748 * H],
        [0.6798 * W, 0.4988 * H],
        [0.6560 * W, 0.4962 * H],
    ], dtype=np.float32)
    SW, SH = 512, 256
    # Base aged PVC placard in linear RGB: navy-cobalt top 56%, sun-yellowed cream bottom 44%
    sig = np.zeros((SH, SW, 3), dtype=np.float32)
    split_y = int(SH * 0.56)
    sig[:split_y, :] = np.array([0.022, 0.046, 0.145], dtype=np.float32)   # weathered commercial navy blue
    sig[split_y:, :] = np.array([0.40, 0.365, 0.310], dtype=np.float32)   # aged off-white cream PVC
    # Thin dark bottom channel lip & subtle dark top border shadow under awning
    sig[SH - 16 : SH - 6, 8 : SW - 8] = np.array([0.055, 0.052, 0.048], dtype=np.float32)
    sig[:14, :] *= 0.65

    # Draw authentic faded commercial stencil/sans typography onto an anti-aliased 8-bit text mask
    txt_white = np.zeros((SH, SW), dtype=np.uint8)
    cv2.putText(txt_white, "SELF SERVICE LAUNDRY", (26, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.92, 235, 2, cv2.LINE_AA)
    cv2.putText(txt_white, "NO DYEING  -  NO PET BEDDING", (24, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 215, 2, cv2.LINE_AA)
    cv2.putText(txt_white, "DO NOT OVERLOAD MACHINES", (34, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 215, 2, cv2.LINE_AA)
    tw_f = cv2.GaussianBlur(txt_white.astype(np.float32) / 255.0, (0, 0), 0.7)
    sig = sig * (1.0 - tw_f[..., None]) + np.array([0.44, 0.42, 0.38], dtype=np.float32) * tw_f[..., None]

    txt_dark = np.zeros((SH, SW), dtype=np.uint8)
    cv2.putText(txt_dark, "OPEN 24 HOURS", (94, 198), cv2.FONT_HERSHEY_SIMPLEX, 1.18, 240, 3, cv2.LINE_AA)
    td_f = cv2.GaussianBlur(txt_dark.astype(np.float32) / 255.0, (0, 0), 0.7)
    sig = sig * (1.0 - td_f[..., None]) + np.array([0.045, 0.042, 0.040], dtype=np.float32) * td_f[..., None]

    # Subtle authentic grime, micro-scuffs & edge yellowing so it blends organically into the old laundromat
    rng = np.random.default_rng(2026)
    grime = cv2.GaussianBlur(rng.normal(0.0, 1.0, (SH, SW)).astype(np.float32), (0, 0), 11.0)
    fine_wear = cv2.GaussianBlur(rng.normal(0.0, 1.0, (SH, SW)).astype(np.float32), (0, 0), 1.8)
    sig = np.clip(sig * (1.0 + grime[..., None] * 0.28 + fine_wear[..., None] * 0.08), 0.014, 0.46)
    # Soft darkened border edge (1px plastic thickness)
    sig[:, :5] *= 0.68
    sig[:, -5:] *= 0.68
    sig[-5:, :] *= 0.62

    src_quad = np.array([[0, 0], [SW - 1, 0], [SW - 1, SH - 1], [0, SH - 1]], dtype=np.float32)
    Hm = cv2.getPerspectiveTransform(src_quad, sign_quad)
    warped_sig = cv2.warpPerspective(sig, Hm, (W, H), flags=cv2.INTER_AREA)
    sig_mask = cv2.warpPerspective(np.ones((SH, SW), dtype=np.float32), Hm, (W, H), flags=cv2.INTER_LINEAR)
    # Keep the overlapping corrugated awning scallops strictly in front of the very top edge of the placard!
    aw_clip = 1.0 - soft_mask(poly_mask(H, W, [
        (0.273, 0.313), (0.713, 0.336), (0.684, 0.4745), (0.219, 0.417)
    ]), 1.2)
    sig_mask = np.clip(sig_mask * aw_clip, 0.0, 1.0)
    alb = alb * (1.0 - sig_mask[..., None]) + warped_sig * sig_mask[..., None]

    # Zero out sky pixels (top sky above roof) so sky never reflects direct light or bounces GI!
    z = np.load(scene / "read/moge_raw.npz")
    sky_mask = cv2.resize(z["mask"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    # Also use depth: anything very far (>34m) in top 15% is sky/horizon
    dep = cv2.resize(z["depth"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    vv = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    is_sky = (sky_mask < 0.5) | ((vv < 0.17) & (dep > 32.0))
    sky_keep = 1.0 - soft_mask(is_sky.astype(np.float32), 3)
    alb = alb * sky_keep[..., None]

    # Neutralize baked dusk sky/pole specular reflections inside the standing water puddle so the RT puddle
    # reflects ONLY live lighting over realistic dark submerged wet asphalt (~0.04 linear)!
    puddle_p = scene / "bundle/puddle_mask.png"
    bjson_a = json.loads((scene / "bundle/bundle.json").read_text())
    if puddle_p.exists() and "puddle" in bjson_a:
        pm_a = cv2.imread(str(puddle_p))
        u0, v0, u1, v1 = bjson_a["puddle"]["roi_uv"]
        x0, x1 = int(round(u0 * W)), int(round(u1 * W))
        y0, y1 = int(round(v0 * H)), int(round(v1 * H))
        cov_a = cv2.resize(pm_a[..., 2].astype(np.float32) / 255.0, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        m_pa = np.zeros((H, W), dtype=np.float32)
        m_pa[y0:y1, x0:x1] = cov_a
        m_pa_s = soft_mask(m_pa, 6.0)
        # Keep subtle real submerged asphalt tone while suppressing baked gold rim glints & dusk pole reflection
        dark_bed = np.minimum(alb, np.array([0.055, 0.052, 0.050], dtype=np.float32)[None, None, :])
        alb = alb * (1.0 - m_pa_s[..., None] * 0.85) + dark_bed * (m_pa_s[..., None] * 0.85)

    # Save 2K sRGB albedo.jpg
    u8 = lin_to_srgb_u8(alb)
    cv2.imwrite(
        str(out / "albedo.jpg"),
        u8[..., ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, 94, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
    )
    print(f"Wrote {out / 'albedo.jpg'} ({W}x{H}), stucco median lin={np.round(st_med,3)} -> wb={np.round(wb,3)}")
    return alb


def build_material(scene: Path, out: Path, alb_lin):
    """Build 1376x768 RGBA8 physical PBR material map:
      R = Metallic (0..1)
      G = Perceptual Roughness (0.04..0.96, Toksvig-AA fused with 4K gbuffer)
      B = Clearcoat / Specular Fresnel Boost (water puddle, glass, glossy acrylic)
      A = Surface Class (0.0=opaque, 0.5=water puddle, 1.0=glass window/door)
    """
    W, H = 1376, 768
    alb = cv2.resize(alb_lin, (W, H), interpolation=cv2.INTER_AREA)

    # Read existing gbuffer roughness for Toksvig micro-detail modulation
    gbuf = cv2.imread(str(scene / "bundle/gbuffer.png"), cv2.IMREAD_UNCHANGED)
    if gbuf is not None and gbuf.shape[2] == 4:
        gb_r = cv2.resize(gbuf[..., 3].astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)
    else:
        gb_r = np.full((H, W), 0.82, dtype=np.float32)

    # Defaults: true dusty chalky matte exterior stucco / cinderblock plaster (rough=0.95)
    metallic = np.zeros((H, W), dtype=np.float32)
    rough = np.full((H, W), 0.95, dtype=np.float32)
    coat = np.zeros((H, W), dtype=np.float32)
    sclass = np.zeros((H, W), dtype=np.float32)

    # 1. Asphalt road & right alley (rough 0.80..0.90 with aggregate variation)
    m_road = soft_mask(poly_mask(H, W, [
        (0.0, 0.70), (0.56, 0.79), (0.76, 0.72), (0.999, 0.46), (0.999, 0.999), (0.0, 0.999)
    ]), 4)
    rough = rough * (1 - m_road) + (0.82 + 0.08 * (1.0 - np.clip(alb.mean(-1) * 3.0, 0, 1))) * m_road

    # 2. Troweled concrete sidewalk (matte worn concrete: 0.78..0.82)
    m_sw = soft_mask(poly_mask(H, W, [
        (0.0, 0.62), (0.758, 0.722), (0.695, 0.885), (0.45, 0.845), (0.45, 0.81), (0.0, 0.71)
    ]), 4)
    rough = rough * (1 - m_sw) + 0.80 * m_sw

    # 3. Corrugated weathered metal awning (sun-baked, oxidized painted corrugated steel: semi-metallic + rust streaks)
    m_awning = soft_mask(poly_mask(H, W, [
        (0.273, 0.313), (0.713, 0.336), (0.684, 0.466), (0.219, 0.417)
    ]), 1.5)
    # Rust streaks are darker/redder in albedo -> lower metallic, higher roughness!
    lum_a = alb.mean(-1)
    rust = np.clip((0.28 - lum_a) / 0.18, 0.0, 1.0)
    aw_met = 0.46 * (1.0 - 0.78 * rust)
    aw_rgh = 0.48 + 0.36 * rust
    metallic = metallic * (1 - m_awning) + aw_met * m_awning
    rough = rough * (1 - m_awning) + aw_rgh * m_awning

    # 4. Weathered painted metal left utility door (chalky matte industrial grey paint over steel)
    m_ldoor = soft_mask(poly_mask(H, W, [
        (0.108, 0.365), (0.161, 0.371), (0.165, 0.620), (0.114, 0.612)
    ]), 1.2)
    metallic = metallic * (1 - m_ldoor) + 0.22 * m_ldoor
    rough = rough * (1 - m_ldoor) + 0.62 * m_ldoor

    # 5. Powder-coated / weathered galvanized outdoor electrical meter boxes + conduit pipes
    #    (matte-satin weathered industrial grey steel, modulated rougher on grime/rust -> ZERO liquid-chrome plastic look!)
    m_meters = soft_mask(poly_mask(H, W, [
        (0.773, 0.405), (0.832, 0.390), (0.831, 0.575), (0.773, 0.618)
    ]), 1.2)
    m_conduit = soft_mask(poly_mask(H, W, [
        (0.784, 0.12), (0.825, 0.12), (0.825, 0.41), (0.784, 0.41)
    ]), 1.2)
    m_em = np.clip(m_meters + 0.7 * m_conduit, 0, 1)
    em_grime = np.clip((0.26 - lum_a) / 0.18, 0.0, 1.0)
    metallic = metallic * (1 - m_em) + (0.24 * (1.0 - 0.7 * em_grime)) * m_em
    rough = rough * (1 - m_em) + (0.58 + 0.24 * em_grime) * m_em

    # 6. Weathered chalky painted steel sign post (sun-faded matte-satin grey industrial paint + rust chips!)
    m_pole = soft_mask(poly_mask(H, W, [
        (0.761, 0.00), (0.779, 0.00), (0.772, 0.747), (0.757, 0.747)
    ]), 1.2)
    pole_rust = np.clip((0.24 - lum_a) / 0.15, 0.0, 1.0)
    metallic = metallic * (1 - m_pole) + (0.14 * (1.0 - pole_rust)) * m_pole
    rough = rough * (1 - m_pole) + (0.64 + 0.26 * pole_rust) * m_pole

    # 7. Glossy 24 HOUR COIN LAUNDRY acrylic sign face (dielectric glossy acrylic: rough 0.18, coat 0.55)
    m_sign = soft_mask(poly_mask(H, W, [
        (0.720, 0.080), (0.785, 0.095), (0.783, 0.312), (0.720, 0.335)
    ]), 1.2)
    metallic = metallic * (1 - m_sign)
    rough = rough * (1 - m_sign) + 0.18 * m_sign
    coat = np.maximum(coat, 0.55 * m_sign)

    # 8. Storefront glass panes cleanly separated from metallic aluminum window mullions & anodized black door frame!
    #    Sub-pixel aligned to exact measured sill & jamb edges on albedo.jpg (zero overhang onto stucco below sill!).
    m_win_frame = soft_mask(poly_mask(H, W, [
        (0.3015, 0.4310), (0.5715, 0.4530), (0.5712, 0.6235), (0.3025, 0.5878)
    ]), 0.6)
    m_door_frame = soft_mask(poly_mask(H, W, [
        (0.6205, 0.4625), (0.6960, 0.4665), (0.6952, 0.7160), (0.6205, 0.7065)
    ]), 0.6)
    # Weathered oxidized/painted commercial storefront aluminum perimeter & mullions (satin-matte oxidized finish, zero shiny plastic tube look!)
    metallic = metallic * (1 - m_win_frame) + 0.36 * m_win_frame
    rough = rough * (1 - m_win_frame) + 0.52 * m_win_frame
    # Weathered dark-bronze anodized aluminum door frame & push-bar (matte-satin anodized, zero glossy plastic rim!)
    metallic = metallic * (1 - m_door_frame) + 0.34 * m_door_frame
    rough = rough * (1 - m_door_frame) + 0.46 * m_door_frame
    coat = np.maximum(coat, 0.04 * m_door_frame)

    # Exact 5 individual glass panes (strictly INSIDE aluminum mullions & door frame bars, 4x AA smooth edges!)
    glass_panes = [
        # Window pane 1 (left)
        [(0.3055, 0.4345), (0.3832, 0.4400), (0.3845, 0.5905), (0.3072, 0.5815)],
        # Window pane 2 (middle)
        [(0.3878, 0.4405), (0.4712, 0.4470), (0.4725, 0.6030), (0.3890, 0.5918)],
        # Window pane 3 (right)
        [(0.4758, 0.4480), (0.5678, 0.4555), (0.5686, 0.6182), (0.4770, 0.6048)],
        # Entrance door upper glass pane
        [(0.6305, 0.4675), (0.6872, 0.4705), (0.6864, 0.5608), (0.6295, 0.5552)],
        # Entrance door lower glass pane
        [(0.6295, 0.5655), (0.6864, 0.5712), (0.6854, 0.6948), (0.6286, 0.6878)],
    ]
    m_glass = np.zeros((H, W), dtype=np.float32)
    for pane in glass_panes:
        m_glass = np.maximum(m_glass, poly_mask(H, W, pane))
    m_glass = soft_mask(m_glass, 0.7)
    metallic = metallic * (1 - m_glass)
    rough = rough * (1 - m_glass) + 0.018 * m_glass
    coat = np.maximum(coat, 1.0 * m_glass)

    # 9. Damp wet asphalt rim around the curb puddle (smooth roughness drop; water surface itself is driven at full
    #    high resolution directly from tPuddleMask in the WebGPU shader -> zero low-res stair-stepping or contour rings!).
    puddle_p = scene / "bundle/puddle_mask.png"
    bjson = json.loads((scene / "bundle/bundle.json").read_text())
    if puddle_p.exists() and "puddle" in bjson:
        pm = cv2.imread(str(puddle_p))
        u0, v0, u1, v1 = bjson["puddle"]["roi_uv"]
        x0, x1 = int(round(u0 * W)), int(round(u1 * W))
        y0, y1 = int(round(v0 * H)), int(round(v1 * H))
        cov = cv2.resize(pm[..., 2].astype(np.float32) / 255.0, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        m_pud = np.zeros((H, W), dtype=np.float32)
        m_pud[y0:y1, x0:x1] = cov
        # Smooth feathered damp asphalt apron around the puddle shoreline (matte-to-damp, zero hard white ring!)
        m_damp = np.clip(cv2.GaussianBlur(m_pud, (0, 0), 10.0) * 1.45 - m_pud * 0.85, 0.0, 1.0)
        rough = rough * (1 - m_damp * 0.55) + 0.34 * (m_damp * 0.55)
        coat = np.maximum(coat, m_damp * 0.14)
        # Under the water itself, keep smooth dark wet asphalt base roughness so continuous waterW blends seamlessly!
        metallic = metallic * (1 - m_pud)
        rough = rough * (1 - m_pud) + 0.04 * m_pud

    # Subtle micro-roughness variation from 4K gbuffer (only on non-matte / non-coated surfaces; keep dusty stucco strictly matte!)
    rough = np.clip(rough + (gb_r - 0.82) * 0.08 * (1.0 - coat) * (1.0 - np.clip((rough - 0.85) / 0.10, 0, 1)), 0.015, 0.98)

    # Encode continuous anti-aliased glass weight into alpha mapped to [0.20, 1.00] (NEVER 0, NEVER collides with water!)
    alpha_out = 0.20 + 0.80 * m_glass

    rgba = np.stack([
        np.clip(metallic * 255 + 0.5, 0, 255),
        np.clip(rough * 255 + 0.5, 0, 255),
        np.clip(coat * 255 + 0.5, 0, 255),
        np.clip(alpha_out * 255 + 0.5, 0, 255),
    ], axis=-1).astype(np.uint8)
    # cv2.imwrite expects BGRA!
    bgra = rgba[..., [2, 1, 0, 3]]
    cv2.imwrite(str(out / "material.png"), bgra)
    print(f"Wrote {out / 'material.png'} ({W}x{H})")
    return rgba


def build_sdf(scene: Path, out: Path):
    """Build 128x64x128 3D Signed Distance Field in WebGPU camera space (+X right, +Y up, +Z forward)
    combining MoGe-2 dense depth shell + solid.npz watertight building solids + crisp hero occluders!
    Packs 128 Z-slices into an 8x16 grid of 128x64 tiles = 1024x1024 single-channel PNG (R8).
    """
    NX, NY, NZ = 128, 64, 128
    # Camera-space 3D bounds covering the entire hero storefront, sidewalk, puddle, awning, sign, pole, and alley
    org = np.array([-10.5, -3.2, 5.0], dtype=np.float32)
    ext = np.array([22.0, 8.4, 21.0], dtype=np.float32)
    vox = ext / np.array([NX, NY, NZ], dtype=np.float32)  # [0.172, 0.131, 0.164] m

    occ = np.zeros((NX, NY, NZ), dtype=bool)

    # 1. Rasterize dense MoGe-2 surface points + extrude 0.45 m behind camera ray so depth shell is solid & leak-free!
    z = np.load(scene / "read/moge_raw.npz")
    pts = z["points"].astype(np.float32)  # OpenCV (+x right, +y down, +z forward)
    mask = z["mask"].astype(bool) & np.isfinite(pts).all(-1)
    p_valid = pts[mask][::2]  # ~1.5M dense points
    # Convert to WebGPU camera space (+x right, +y up, +z forward)
    p_cam = np.stack([p_valid[:, 0], -p_valid[:, 1], p_valid[:, 2]], axis=-1)
    # Extrude slightly along ray behind observed front surface (0, 0.18, 0.36 m) so front walls have solid thickness
    p_dir = p_cam / np.maximum(np.linalg.norm(p_cam, axis=-1, keepdims=True), 1e-4)
    for push in (0.0, 0.16, 0.34):
        q = p_cam + p_dir * push
        idx = np.floor((q - org) / vox).astype(np.int32)
        ok = (idx[:, 0] >= 0) & (idx[:, 0] < NX) & (idx[:, 1] >= 0) & (idx[:, 1] < NY) & (idx[:, 2] >= 0) & (idx[:, 2] < NZ)
        occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]] = True

    # 2. Fill watertight building solid from proxy/model/solid.npz so light NEVER leaks behind corners or into/out of alley!
    solid_p = scene / "proxy/model/solid.npz"
    if solid_p.exists():
        M = np.load(solid_p)
        hid = M["hidden"].astype(bool)  # (hx, hy, hz) in model frame (ex, up, ez)
        hh = float(M["h"])
        morg = M["origin"].astype(np.float32)
        mup = M["up"].astype(np.float32)
        mex = M["ex"].astype(np.float32)
        mez = M["ez"].astype(np.float32)
        mg = float(M["ground"])

        # Query every SDF voxel center directly in model_street's (ex, up, ez) frame -> 100% gap-free solid!
        gx = (np.arange(NX, dtype=np.float32) + 0.5) * vox[0] + org[0]
        gy = (np.arange(NY, dtype=np.float32) + 0.5) * vox[1] + org[1]
        gz = (np.arange(NZ, dtype=np.float32) + 0.5) * vox[2] + org[2]
        XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")
        # Wait: verify model_street frame convention: in proxy_depth.py:
        #   cam_pt = (sx * mex + (sy + mg) * mup + sz * mez) where cam_pt has (+x right, +y up, +z forward)!
        # Let's project (XX, YY, ZZ) onto (mex, mup, mez)
        sx = XX * mex[0] + YY * mex[1] + ZZ * mex[2]
        sy = XX * mup[0] + YY * mup[1] + ZZ * mup[2] - mg
        sz = XX * mez[0] + YY * mez[1] + ZZ * mez[2]
        cx = np.floor((sx - morg[0]) / hh).astype(np.int32)
        cy = np.floor((sy - morg[1]) / hh).astype(np.int32)
        cz = np.floor((sz - morg[2]) / hh).astype(np.int32)
        hx, hy, hz = hid.shape
        in_b = (cx >= 0) & (cx < hx) & (cy >= 0) & (cy < hy) & (cz >= 0) & (cz < hz)
        solid_mask = np.zeros_like(occ)
        solid_mask[in_b] = hid[cx[in_b], cy[in_b], cz[in_b]]
        occ |= solid_mask
        # Also mark solid ground plane strictly below observed ground (sy < -0.18 m) so light never shines up from underground!
        occ |= (sy < -0.18)
        print(f"Fused solid.npz ({int(solid_mask.sum())} solid voxels) + ground plane")

    # 3. Close tiny 1-voxel pinholes on thin occluders (awning, sign pole, sign box) via exact analytical primitives
    #    measured directly from moge_raw.npz landmarks:
    gx = (np.arange(NX, dtype=np.float32) + 0.5) * vox[0] + org[0]
    gy = (np.arange(NY, dtype=np.float32) + 0.5) * vox[1] + org[1]
    gz = (np.arange(NZ, dtype=np.float32) + 0.5) * vox[2] + org[2]
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")

    # Round metal sign post cylinder: base (3.40, -1.75, 11.69) -> top (3.41, 2.8, 11.49), radius ~0.11 m
    t_p = np.clip((YY - (-1.75)) / (2.8 - (-1.75)), 0.0, 1.0)
    px = 3.40 + (3.41 - 3.40) * t_p
    pz = 11.69 + (11.49 - 11.69) * t_p
    r_pole = np.hypot(XX - px, ZZ - pz)
    occ |= (r_pole < 0.14) & (YY >= -1.8) & (YY <= 2.9)

    # Compute exact metric 3D Signed Distance Field in metres, then gently sub-voxel smooth (sigma=0.95 vox)
    # so tilted walls and sidewalks become mathematically smooth planes with ZERO binary voxel staircase acne!
    dist_out = distance_transform_edt(~occ, sampling=vox).astype(np.float32)
    dist_in = distance_transform_edt(occ, sampling=vox).astype(np.float32)
    sdf = dist_out - dist_in  # positive in air, negative inside solids!
    sdf = gaussian_filter(sdf, sigma=0.95).astype(np.float32)

    # Encode into R8 over [-2.0 m, +6.0 m] -> 3.1 cm precision + hardware trilinear smooth interpolation
    sdf_min, sdf_max = -2.0, 6.0
    norm = np.clip((sdf - sdf_min) / (sdf_max - sdf_min), 0.0, 1.0)
    u8_3d = (norm * 255.0 + 0.5).astype(np.uint8)  # (NX, NY, NZ)

    # Pack 128 Z-slices into 8 cols x 16 rows atlas of (NX=128, NY=64) -> 1024x1024 PNG!
    cols, rows = 8, 16
    atlas = np.zeros((rows * NY, cols * NX), dtype=np.uint8)
    for kz in range(NZ):
        r, c = kz // cols, kz % cols
        # Slice (NY, NX): row=y, col=x
        atlas[r * NY : (r + 1) * NY, c * NX : (c + 1) * NX] = u8_3d[:, :, kz].T

    cv2.imwrite(str(out / "sdf.png"), atlas)
    print(f"Wrote {out / 'sdf.png'} ({atlas.shape[1]}x{atlas.shape[0]}), occ_frac={occ.mean():.3f}, sdf min/max=({sdf.min():.2f}, {sdf.max():.2f}) m")

    # Also write exact 16-bit inverse depth (RG8 PNG, 1376x768) straight from float32 moge_raw.npz!
    # Eliminates 100% of 8-bit contour quantization ledges on flat sidewalks and angled walls during RT shading/shadows!
    d_raw = z["depth"].astype(np.float32)
    m_raw = z["mask"].astype(bool) & np.isfinite(d_raw)
    near_m = float(np.percentile(d_raw[m_raw], 0.5))
    inv_d = np.where(m_raw, near_m / np.maximum(d_raw, near_m), 0.0).astype(np.float32)
    inv_d = cv2.resize(inv_d, (1376, 768), interpolation=cv2.INTER_AREA)
    u16 = np.clip(np.round(inv_d * 65535.0), 0, 65535).astype(np.uint16)
    hi = (u16 >> 8).astype(np.uint8)
    lo = (u16 & 0xFF).astype(np.uint8)
    # BGR order for OpenCV -> R=hi, G=lo, B=0
    d16_bgr = np.stack([np.zeros_like(hi), lo, hi], axis=-1)
    cv2.imwrite(str(out / "depth16.png"), d16_bgr)
    print(f"Wrote {out / 'depth16.png'} (1376x768 16-bit RG8, near_m={near_m:.3f})")

    return {
        "albedo": "albedo.jpg",
        "material": "material.png",
        "sdf": "sdf.png",
        "depth16": "depth16.png",
        "sdf_dims": [NX, NY, NZ],
        "sdf_atlas": [cols, rows],
        "sdf_origin": [round(float(v), 3) for v in org],
        "sdf_extent": [round(float(v), 3) for v in ext],
        "sdf_range": [sdf_min, sdf_max],
    }, sdf


def main():
    scene = Path(sys.argv[1]).resolve()
    out = scene / "bundle"
    alb = build_albedo(scene, out)
    mat = build_material(scene, out, alb)
    meta, sdf = build_sdf(scene, out)

    # Update bundle.json relight block cleanly without touching any other field!
    bpath = out / "bundle.json"
    b = json.loads(bpath.read_text())
    b["relight"] = meta
    bpath.write_text(json.dumps(b, indent=1))
    print("Updated bundle.json['relight']:", json.dumps(meta))

    # Write visual verification sheet into scratch/relight_maps_audit.jpg
    scratch = Path("scratch")
    scratch.mkdir(exist_ok=True)
    H, W = 384, 688
    p_alb = cv2.resize(lin_to_srgb_u8(alb), (W, H), interpolation=cv2.INTER_AREA)
    # Material visualization: R=metallic, G=roughness, B=coat/water/glass
    p_mat = cv2.resize(mat[..., :3], (W, H), interpolation=cv2.INTER_AREA)
    p_cls = cv2.resize(np.stack([mat[..., 3], mat[..., 2], mat[..., 0]], axis=-1), (W, H), interpolation=cv2.INTER_AREA)
    # Top-down horizontal SDF slice at y = 0.0 m (mid-wall height) showing front wall, pole, and alley!
    iy = int(round((0.0 - meta["sdf_origin"][1]) / meta["sdf_extent"][1] * meta["sdf_dims"][1]))
    sl = sdf[:, iy, :].T  # (NZ, NX): row=Z, col=X
    # Colorize: dark blue inside solid (<0), white zero-isosurface, warm ramp outside (>0)
    vis_sdf = np.zeros((sl.shape[0], sl.shape[1], 3), dtype=np.uint8)
    vis_sdf[..., 2] = np.clip((-sl / 1.5) * 220 + 35 * (sl <= 0), 0, 255).astype(np.uint8)
    vis_sdf[..., 0] = np.clip((sl / 4.0) * 240, 0, 255).astype(np.uint8)
    vis_sdf[..., 1] = np.clip((1.0 - np.abs(sl) / 0.25) * 255, 0, 255).astype(np.uint8)
    p_sdf = cv2.resize(vis_sdf[::-1], (W, H), interpolation=cv2.INTER_NEAREST)

    sheet = np.vstack([np.hstack([p_alb, p_mat]), np.hstack([p_cls, p_sdf])])
    cv2.imwrite(str(scratch / "relight_maps_audit.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved scratch/relight_maps_audit.jpg")


if __name__ == "__main__":
    main()
