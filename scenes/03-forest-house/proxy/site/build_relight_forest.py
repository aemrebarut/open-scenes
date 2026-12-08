"""Build real-time 60 Hz 3D ray-tracing & Marso-calibrated PBR relighting assets for 03-forest-house:

  1. bundle/albedo.jpg   (2752x1536 sRGB): clean, shadow-free, zero-diffusion-artifact physical diffuse albedo from locked base.jpg
  2. bundle/material.png (1376x768 RGBA8): R=metallic, G=roughness (Marso-calibrated), B=wet clearcoat, A=glass [0.20..1.00]
  3. bundle/sdf.png      (1024x1024 R8):   128x64x128 3D Signed Distance Field in camera space fusing MoGe-2 + watertight 3D
                                           cottage/workshop/chimney + 4 Sitka spruce trunks + utility pole + continuous glen DEM!
  4. bundle/depth16.png  (1376x768 RG8):   exact 16-bit inverse depth from float32 moge_raw.npz (zero contour banding!)

usage:
  python scenes/03-forest-house/proxy/site/build_relight_forest.py scenes/03-forest-house
"""
import json
import sys
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt, gaussian_filter


def load_lin(path: Path):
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
    """Zero-diffusion-artifact physical diffuse albedo directly from locked overcast unlit base.jpg."""
    W, H = 2752, 1536
    base = load_lin(scene / "bundle/base.jpg")
    base = cv2.resize(base, (W, H), interpolation=cv2.INTER_AREA)

    # Neutralize cool overcast Scottish sky cast using neutral granite cottage stone wall (u=[0.47,0.54], v=[0.57,0.68])
    stone_patch = base[int(0.57 * H):int(0.68 * H), int(0.47 * W):int(0.54 * W)]
    st_med = np.median(stone_patch.reshape(-1, 3), axis=0)
    # Wet Scottish grey-brown granite has true diffuse albedo ~[0.20, 0.19, 0.18] linear
    target_stone = np.array([0.20, 0.19, 0.18], dtype=np.float32)
    wb = np.clip(target_stone / np.maximum(st_med, 1e-3), 0.5, 5.2)
    alb = np.clip(base * wb[None, None, :], 0.014, 0.72)

    # Gentle highlight shoulder on specular sky-reflecting wet roof sheets so corrugated tin albedo stays physical (~0.38 max)
    lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    excess = np.maximum(lum - 0.36, 0.0)
    comp = np.where(lum > 0.36, (0.36 + 0.18 * excess / (0.28 + excess)) / np.maximum(lum, 1e-5), 1.0)
    alb = np.clip(alb * comp[..., None], 0.014, 0.58)

    # Zero out open sky so sky never catches direct RT light or bounces GI
    z = np.load(scene / "read/moge_raw.npz")
    sky_mask = cv2.resize(z["mask"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    dep = cv2.resize(z["depth"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    vv = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    is_sky = (sky_mask < 0.5) | ((vv < 0.34) & (dep > 52.0))
    sky_keep = 1.0 - soft_mask(is_sky.astype(np.float32), 4.0)
    alb = alb * sky_keep[..., None]

    # Darken submerged mud bed inside the forestry track water puddle so RT puddle reflects live light cleanly
    puddle_p = scene / "bundle/track_puddle_mask.png"
    bjson = json.loads((scene / "bundle/bundle.json").read_text())
    if puddle_p.exists() and "puddle" in bjson:
        pm = cv2.imread(str(puddle_p))
        u0, v0, u1, v1 = bjson["puddle"]["roi_uv"]
        x0, x1 = int(round(u0 * W)), int(round(u1 * W))
        y0, y1 = int(round(v0 * H)), int(round(v1 * H))
        cov = cv2.resize(pm[..., 2].astype(np.float32) / 255.0, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        m_pa = np.zeros((H, W), dtype=np.float32)
        m_pa[y0:y1, x0:x1] = cov
        m_pa_s = soft_mask(m_pa, 5.0)
        dark_mud = np.minimum(alb, np.array([0.045, 0.042, 0.038], dtype=np.float32)[None, None, :])
        alb = alb * (1.0 - m_pa_s[..., None] * 0.80) + dark_mud * (m_pa_s[..., None] * 0.80)

    u8 = lin_to_srgb_u8(alb)
    cv2.imwrite(
        str(out / "albedo.jpg"),
        u8[..., ::-1],
        [cv2.IMWRITE_JPEG_QUALITY, 94, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
    )
    print(f"Wrote {out / 'albedo.jpg'} ({W}x{H}), stone med={np.round(st_med, 3)} -> wb={np.round(wb, 3)}")
    return alb


def build_material(scene: Path, out: Path, alb_lin):
    """Marso-calibrated Scottish forest PBR material map (1376x768 RGBA8):
      R = Metallic (bare corrugated tin ribs only; moss = 0!)
      G = Perceptual Roughness (wet slate 0.24, tin 0.30, moss 0.88, stone 0.64, bark 0.78, fern 0.40, floor 0.88)
      B = Wet Clearcoat / Specular sheen (wet slate, bare tin, glass, puddle, fern cuticle; moss stays matte!)
      A = Glass mask mapped to [0.20, 1.00]
    """
    W, H = 1376, 768
    alb = cv2.resize(alb_lin, (W, H), interpolation=cv2.INTER_AREA)
    lum = 0.2126 * alb[..., 0] + 0.7152 * alb[..., 1] + 0.0722 * alb[..., 2]
    green_ex = np.clip((alb[..., 1] - np.maximum(alb[..., 0], alb[..., 2]) * 0.96) / np.maximum(lum + 0.02, 0.04), 0.0, 1.0)

    gbuf = cv2.imread(str(scene / "bundle/gbuffer.png"), cv2.IMREAD_UNCHANGED)
    if gbuf is not None and gbuf.shape[2] == 4:
        gb_r = cv2.resize(gbuf[..., 3].astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)
    else:
        gb_r = np.full((H, W), 0.78, dtype=np.float32)

    # Defaults: damp Scottish peat forest floor / dead bracken / distant conifers (matte!)
    metallic = np.zeros((H, W), dtype=np.float32)
    rough = np.full((H, W), 0.86, dtype=np.float32)
    coat = np.full((H, W), 0.05, dtype=np.float32)

    # 1. Foreground ferns & right Sitka sapling (from foliage_sway_mask.png): waxy wet botanical cuticle!
    fmask_p = scene / "bundle/foliage_sway_mask.png"
    if fmask_p.exists():
        fm = cv2.resize(cv2.imread(str(fmask_p)), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        fern_w = fm[..., 2]  # R
        con_w = fm[..., 1]   # G
        fol_w = np.clip(fern_w * 0.95 + con_w * 0.65, 0.0, 1.0)
        rough = rough * (1.0 - fol_w) + 0.42 * fol_w
        coat = np.maximum(coat, 0.22 * fern_w + 0.14 * con_w)

    # 2. Wet Scottish slate roof (left main roof slope: u=0.51..0.64, v=0.47..0.64)
    m_slate = soft_mask(poly_mask(H, W, [
        (0.512, 0.495), (0.606, 0.478), (0.654, 0.562), (0.606, 0.618), (0.553, 0.635), (0.506, 0.520)
    ]), 1.5)
    # Moss patches on slate stay matte!
    moss_slate = np.clip(green_ex * 2.8, 0.0, 1.0)
    slate_r = 0.24 * (1.0 - moss_slate) + 0.88 * moss_slate
    rough = rough * (1.0 - m_slate) + slate_r * m_slate
    coat = np.maximum(coat, 0.58 * m_slate * (1.0 - moss_slate))

    # 3. Corrugated galvanized tin main roof right half + workshop lean-to roof (bare tin metallic, moss strictly matte!)
    m_tin = soft_mask(poly_mask(H, W, [
        (0.604, 0.478), (0.680, 0.460), (0.735, 0.550), (0.806, 0.604),
        (0.785, 0.625), (0.676, 0.660), (0.602, 0.602), (0.642, 0.558)
    ]), 1.5)
    moss_tin = np.clip(green_ex * 3.2 + np.clip((0.14 - lum) / 0.10, 0.0, 1.0) * 0.45, 0.0, 1.0)
    tin_met = 0.58 * (1.0 - moss_tin)
    tin_r = 0.28 * (1.0 - moss_tin) + 0.88 * moss_tin
    metallic = metallic * (1.0 - m_tin) + tin_met * m_tin
    rough = rough * (1.0 - m_tin) + tin_r * m_tin
    coat = np.maximum(coat, 0.52 * m_tin * (1.0 - moss_tin))

    # 4. Wet granite stone cottage masonry & chimney
    m_stone = soft_mask(poly_mask(H, W, [
        (0.456, 0.578), (0.495, 0.505), (0.492, 0.440), (0.528, 0.440), (0.526, 0.505),
        (0.556, 0.630), (0.614, 0.612), (0.618, 0.745), (0.558, 0.755), (0.456, 0.695)
    ]), 1.8)
    rough = rough * (1.0 - m_stone) + 0.64 * m_stone
    coat = np.maximum(coat, 0.16 * m_stone)

    # 5. Weathered dark workshop timber walls & vertical plank door
    m_shed = soft_mask(poly_mask(H, W, [
        (0.612, 0.605), (0.682, 0.655), (0.795, 0.615), (0.795, 0.720), (0.688, 0.775), (0.614, 0.742)
    ]), 1.5)
    rough = rough * (1.0 - m_shed) + 0.68 * m_shed
    coat = np.maximum(coat, 0.12 * m_shed)

    # 6. Cottage & workshop glass window panes (crisp wet glass specular catchlights!)
    glass_panes = [
        # Stone wall front sash window
        [(0.594, 0.634), (0.611, 0.630), (0.611, 0.706), (0.594, 0.710)],
        # Tiny 2-pane workshop door transom window
        [(0.622, 0.616), (0.639, 0.622), (0.639, 0.637), (0.622, 0.630)],
        # Workshop front glazing strip
        [(0.642, 0.645), (0.691, 0.668), (0.691, 0.712), (0.642, 0.696)],
        # Workshop right glazing strip
        [(0.694, 0.665), (0.746, 0.645), (0.746, 0.694), (0.694, 0.714)],
        # Far-right corrugated wall window
        [(0.764, 0.632), (0.790, 0.622), (0.790, 0.668), (0.764, 0.678)],
    ]
    m_glass = np.zeros((H, W), dtype=np.float32)
    for pane in glass_panes:
        m_glass = np.maximum(m_glass, poly_mask(H, W, pane))
    m_glass = soft_mask(m_glass, 0.8)
    metallic = metallic * (1.0 - m_glass)
    rough = rough * (1.0 - m_glass) + 0.025 * m_glass
    coat = np.maximum(coat, 0.96 * m_glass)

    # 7. Muddy forestry track standing water puddle (full resolution mask!)
    puddle_p = scene / "bundle/track_puddle_mask.png"
    bjson = json.loads((scene / "bundle/bundle.json").read_text())
    if puddle_p.exists() and "puddle" in bjson:
        pm = cv2.imread(str(puddle_p))
        u0, v0, u1, v1 = bjson["puddle"]["roi_uv"]
        x0, x1 = int(round(u0 * W)), int(round(u1 * W))
        y0, y1 = int(round(v0 * H)), int(round(v1 * H))
        cov = cv2.resize(pm[..., 2].astype(np.float32) / 255.0, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        m_pud = np.zeros((H, W), dtype=np.float32)
        m_pud[y0:y1, x0:x1] = cov
        m_damp = np.clip(cv2.GaussianBlur(m_pud, (0, 0), 8.0) * 1.4 - m_pud * 0.8, 0.0, 1.0)
        rough = rough * (1.0 - m_damp * 0.45) + 0.38 * (m_damp * 0.45)
        coat = np.maximum(coat, m_damp * 0.16)
        metallic = metallic * (1.0 - m_pud)
        rough = rough * (1.0 - m_pud) + 0.035 * m_pud
        coat = np.maximum(coat, 0.88 * m_pud)

    # Subtle micro-roughness variation from 4K gbuffer
    rough = np.clip(rough + (gb_r - 0.78) * 0.08 * (1.0 - coat * 0.8), 0.02, 0.96)
    alpha_out = 0.20 + 0.80 * m_glass

    rgba = np.stack([
        np.clip(metallic * 255 + 0.5, 0, 255),
        np.clip(rough * 255 + 0.5, 0, 255),
        np.clip(coat * 255 + 0.5, 0, 255),
        np.clip(alpha_out * 255 + 0.5, 0, 255),
    ], axis=-1).astype(np.uint8)
    cv2.imwrite(str(out / "material.png"), rgba[..., [2, 1, 0, 3]])
    print(f"Wrote {out / 'material.png'} ({W}x{H})")
    return rgba


def build_sdf(scene: Path, out: Path):
    """Build 128x64x128 3D Signed Distance Field in WebGPU camera space (+X right, +Y up, +Z forward)
    fusing MoGe-2 surface shell + watertight 3D cottage/workshop/chimney + 4 Sitka trunks + utility pole + DEM!
    """
    NX, NY, NZ = 128, 64, 128
    org = np.array([-13.0, -5.0, 2.0], dtype=np.float32)
    ext = np.array([26.0, 11.0, 26.0], dtype=np.float32)
    vox = ext / np.array([NX, NY, NZ], dtype=np.float32)
    occ = np.zeros((NX, NY, NZ), dtype=bool)

    # 1. Dense MoGe-2 surface shell extruded slightly behind camera ray
    z = np.load(scene / "read/moge_raw.npz")
    pts = z["points"].astype(np.float32)
    mask = z["mask"].astype(bool) & np.isfinite(pts).all(-1)
    p_valid = pts[mask][::2]
    p_cam = np.stack([p_valid[:, 0], -p_valid[:, 1], p_valid[:, 2]], axis=-1)
    p_dir = p_cam / np.maximum(np.linalg.norm(p_cam, axis=-1, keepdims=True), 1e-4)
    for push in (0.0, 0.18, 0.36):
        q = p_cam + p_dir * push
        idx = np.floor((q - org) / vox).astype(np.int32)
        ok = (idx[:, 0] >= 0) & (idx[:, 0] < NX) & (idx[:, 1] >= 0) & (idx[:, 1] < NY) & (idx[:, 2] >= 0) & (idx[:, 2] < NZ)
        occ[idx[ok, 0], idx[ok, 1], idx[ok, 2]] = True

    # Voxel grid in camera space (NX, NY, NZ)
    gx = (np.arange(NX, dtype=np.float32) + 0.5) * vox[0] + org[0]
    gy = (np.arange(NY, dtype=np.float32) + 0.5) * vox[1] + org[1]
    gz = (np.arange(NZ, dtype=np.float32) + 0.5) * vox[2] + org[2]
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="ij")

    spec = json.loads((scene / "proxy/site/site_spec.json").read_text())
    R_c2w = np.array(spec["camera"]["R_c2w"], dtype=np.float32)
    # Transform all voxel centers into site world frame (X_w right, Y_w forward, Z_w up)
    WX = R_c2w[0, 0] * XX + R_c2w[0, 1] * YY + R_c2w[0, 2] * ZZ
    WY = R_c2w[1, 0] * XX + R_c2w[1, 1] * YY + R_c2w[1, 2] * ZZ
    WZ = R_c2w[2, 0] * XX + R_c2w[2, 1] * YY + R_c2w[2, 2] * ZZ

    # 2. Continuous Scottish glen DEM ground volume (everything below DEM is solid earth!)
    dem_p = scene / "proxy/site/site_dem_clean.npz"
    if dem_p.exists():
        dem = np.load(dem_p)
        z_grid = dem["dem_z"].astype(np.float32)  # (ny=256, nx=168)
        ox, oy = float(dem["origin_xy"][0]), float(dem["origin_xy"][1])
        cell = float(dem["cell_m"])
        ix = np.clip(np.floor((WX - ox) / cell).astype(np.int32), 0, z_grid.shape[1] - 1)
        iy = np.clip(np.floor((WY - oy) / cell).astype(np.int32), 0, z_grid.shape[0] - 1)
        z_ground = z_grid[iy, ix]
        occ |= (WZ < z_ground - 0.14)
        print("Fused continuous Scottish glen DEM ground volume")

    # 3. Watertight 3D stone cottage + pitched roof + mossy lean-to workshop + chimney!
    c3 = spec["cottage_3d"]
    u_ax = np.array(c3["u_ax"], dtype=np.float32)
    v_ax = np.array(c3["v_ax"], dtype=np.float32)
    fl0 = np.array(c3["fl_base_w"], dtype=np.float32)
    pad_z = float(c3["pad_z"])
    rel_x = WX - fl0[0]
    rel_y = WY - fl0[1]
    u_c = rel_x * u_ax[0] + rel_y * u_ax[1]
    v_c = rel_x * v_ax[0] + rel_y * v_ax[1]  # front face at v_c = 0, back at -2*half_span, workshop protrudes to +ws_protrude
    h_c = WZ - pad_z
    half_s = float(c3["half_span_m"])
    r_len = float(c3["ridge_len_m"])
    eave_h = float(c3["eave_h_m"])
    ridge_h = float(c3["ridge_h_m"])
    # Main cottage body: u in [0, r_len], v in [-2*half_s, 0], height under gable roof
    v_from_ridge = np.abs(v_c + half_s)
    roof_h = ridge_h - (ridge_h - eave_h) * (v_from_ridge / max(half_s, 0.1))
    in_main = (u_c >= -0.05) & (u_c <= r_len + 0.05) & (v_c >= -2.0 * half_s - 0.05) & (v_c <= 0.05) & (h_c >= -0.5) & (h_c <= roof_h)
    occ |= in_main

    # Lean-to workshop annex: u in [ws_start, ws_end], v in [0, ws_protrude], sloped roof from eave_h down to ws_eave_h
    ws_s, ws_e, ws_p, ws_eh = float(c3["ws_start_u_m"]), float(c3["ws_end_u_m"]), float(c3["ws_protrude_m"]), float(c3["ws_eave_h_m"])
    ws_roof = eave_h - (eave_h - ws_eh) * np.clip(v_c / max(ws_p, 0.1), 0.0, 1.0)
    in_ws = (u_c >= ws_s) & (u_c <= ws_e) & (v_c >= -0.1) & (v_c <= ws_p) & (h_c >= -0.5) & (h_c <= ws_roof)
    occ |= in_ws

    # Stone chimney stack around chimney_flue_w
    flue = np.array(c3["chimney_flue_w"], dtype=np.float32)
    in_chim = (np.abs(WX - flue[0]) < 0.42) & (np.abs(WY - flue[1]) < 0.42) & (WZ >= pad_z + eave_h) & (WZ <= flue[2] + 0.05)
    occ |= in_chim

    # 4. Exact 4 foreground Sitka spruce trunks T1..T4 + utility pole cylinders (crisp pinhole-free shadows!)
    for cyl in spec["cylinders"]:
        b = np.array(cyl["base_cam"], dtype=np.float32)
        tp = np.array(cyl["top_cam"], dtype=np.float32)
        ab = tp - b
        ab_len2 = float(np.dot(ab, ab))
        t_proj = np.clip(((XX - b[0]) * ab[0] + (YY - b[1]) * ab[1] + (ZZ - b[2]) * ab[2]) / max(ab_len2, 1e-4), 0.0, 1.0)
        cx = b[0] + ab[0] * t_proj
        cy = b[1] + ab[1] * t_proj
        cz = b[2] + ab[2] * t_proj
        rad = cyl["radius_base_m"] * (1.0 - t_proj) + cyl["radius_top_m"] * t_proj
        d2 = (XX - cx) ** 2 + (YY - cy) ** 2 + (ZZ - cz) ** 2
        occ |= (d2 <= (rad + 0.04) ** 2)
    print(f"Fused watertight cottage, workshop, chimney & {len(spec['cylinders'])} trunks/pole")

    # Smooth metric 3D SDF
    dist_out = distance_transform_edt(~occ, sampling=vox).astype(np.float32)
    dist_in = distance_transform_edt(occ, sampling=vox).astype(np.float32)
    sdf = gaussian_filter(dist_out - dist_in, sigma=0.90).astype(np.float32)

    sdf_min, sdf_max = -2.0, 6.0
    norm = np.clip((sdf - sdf_min) / (sdf_max - sdf_min), 0.0, 1.0)
    u8_3d = (norm * 255.0 + 0.5).astype(np.uint8)

    cols, rows = 8, 16
    atlas = np.zeros((rows * NY, cols * NX), dtype=np.uint8)
    for kz in range(NZ):
        r, c = kz // cols, kz % cols
        atlas[r * NY : (r + 1) * NY, c * NX : (c + 1) * NX] = u8_3d[:, :, kz].T
    cv2.imwrite(str(out / "sdf.png"), atlas)
    print(f"Wrote {out / 'sdf.png'} ({atlas.shape[1]}x{atlas.shape[0]}), occ_frac={occ.mean():.3f}, sdf min/max=({sdf.min():.2f}, {sdf.max():.2f}) m")

    # 16-bit inverse depth (RG8 PNG, 1376x768) matching bundle.json air.near_m!
    bjson = json.loads((out / "bundle.json").read_text())
    near_m = float(bjson["air"]["near_m"])
    d_raw = z["depth"].astype(np.float32)
    m_raw = z["mask"].astype(bool) & np.isfinite(d_raw)
    inv_d = np.where(m_raw, near_m / np.maximum(d_raw, near_m), 0.0).astype(np.float32)
    inv_d = cv2.resize(inv_d, (1376, 768), interpolation=cv2.INTER_AREA)
    u16 = np.clip(np.round(inv_d * 65535.0), 0, 65535).astype(np.uint16)
    hi = (u16 >> 8).astype(np.uint8)
    lo = (u16 & 0xFF).astype(np.uint8)
    cv2.imwrite(str(out / "depth16.png"), np.stack([np.zeros_like(hi), lo, hi], axis=-1))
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

    bpath = out / "bundle.json"
    b = json.loads(bpath.read_text())
    b["relight"] = meta
    bpath.write_text(json.dumps(b, indent=1))
    print("Updated bundle.json['relight']:", json.dumps(meta))

    # Visual audit sheet
    H, W = 384, 688
    p_alb = cv2.resize(lin_to_srgb_u8(alb), (W, H), interpolation=cv2.INTER_AREA)
    p_mat = cv2.resize(mat[..., :3], (W, H), interpolation=cv2.INTER_AREA)
    p_cls = cv2.resize(np.stack([mat[..., 3], mat[..., 2], mat[..., 0]], axis=-1), (W, H), interpolation=cv2.INTER_AREA)
    iy = int(round((-1.8 - meta["sdf_origin"][1]) / meta["sdf_extent"][1] * meta["sdf_dims"][1]))
    sl = sdf[:, iy, :].T
    vis_sdf = np.zeros((sl.shape[0], sl.shape[1], 3), dtype=np.uint8)
    vis_sdf[..., 2] = np.clip((-sl / 1.5) * 220 + 35 * (sl <= 0), 0, 255).astype(np.uint8)
    vis_sdf[..., 0] = np.clip((sl / 4.0) * 240, 0, 255).astype(np.uint8)
    vis_sdf[..., 1] = np.clip((1.0 - np.abs(sl) / 0.25) * 255, 0, 255).astype(np.uint8)
    p_sdf = cv2.resize(vis_sdf[::-1], (W, H), interpolation=cv2.INTER_NEAREST)
    sheet = np.vstack([np.hstack([p_alb, p_mat]), np.hstack([p_cls, p_sdf])])
    cv2.imwrite(str(scene / "proxy/site/relight_maps_audit.jpg"), sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("Saved relight_maps_audit.jpg")


if __name__ == "__main__":
    main()
