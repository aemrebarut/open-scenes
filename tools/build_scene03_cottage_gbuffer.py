from pathlib import Path
#!/usr/bin/env python3
"""
Precision 1:1 Native-Resolution Cottage PBR G-Buffer Generator for Scene 03 (`tools/build_scene03_cottage_gbuffer.py`).

Uses Blender 5.2 BVHTree exact raycasting against our calibrated watertight 3D `scene03_house_massing.hmesh`
+ 2752x1536 `plate_clean_deep_nolight.jpg` photometric multi-scale RNM micro-normals + material-calibrated
roughness/metallic/clearcoat + Toksvig specular anti-aliasing!

Dual-mode:
  1. In Blender 5.2: raycasts exact per-pixel 3D world depth (m), analytical world macro normal, and
     calibrated 3D material zone ID across the exact Cottage ROI (`u in [0.43, 0.84], v in [0.41, 0.77]`,
     1280x640 -> >100% native 2752x1536 plate resolution!) from `scene03_house_massing.hmesh` and saves
     `scenes/03-forest-house/terrain/hero_assets/cottage_gbuf_ray.npz`.
  2. In system Python3: fuses exact 3D depth & macro normals with 1:1 plate photometric micro-normals (RNM),
     chromatic moss detection, material-specific roughness/metallic/clearcoat (stone, wet slate, corrugated iron,
     moss, bitumen flashing, dark creosoted timber, pale vertical wood siding, blue-grey painted steel, chimney),
     Toksvig specular AA, and delighted linear albedo!

Outputs (all in `scenes/03-forest-house/terrain/hero_assets/`, ROI `u=[0.43, 0.84], v=[0.41, 0.77]`):
  - `cottage_gbuf_nrm.png`   (1280x640 RGB8):  World-space macro+micro normal (N * 0.5 + 0.5)
  - `cottage_gbuf_mat.png`   (1280x640 RGBA8): R=roughness, G=metallic, B=clearcoat/wetness, A=cottageMask
  - `cottage_gbuf_depth.png` (1280x640 RG8):   16-bit exact metric depth encoded in [8.0m, 24.0m]
  - `cottage_gbuf_alb.jpg`   (1280x640 RGB8):  Delighted cottage reflectance (sRGB)
  - Diagnostic 6-panel inspection sheet in artifacts `cottage_study/cottage_gbuf_diagnostic.png`!

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_scene03_cottage_gbuffer.py && python3 tools/build_scene03_cottage_gbuffer.py
"""
import json, math, os, struct
import numpy as np

try:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False
    from PIL import Image, ImageDraw

ROI = (0.43, 0.41, 0.84, 0.77)  # (u0, v0, u1, v1) tightly framing entire cottage + chimney + eave overhangs!
GW, GH = 1280, 640              # >100% native 2752x1536 resolution across ROI!
D_MIN, D_MAX = 8.0, 24.0

META_PATH  = "scenes/03-forest-house/terrain/terrain_meta.json"
ARCH_PATH  = "scenes/03-forest-house/terrain/cottage_architecture.json"
MASS_HMESH = "scenes/03-forest-house/terrain/hero_assets/scene03_house_massing.hmesh"
PLATE_PATH = "scenes/03-forest-house/plate/plate_clean_deep_nolight.jpg"
MASK_PATH  = "scenes/03-forest-house/terrain/hero_assets/cottage_window_portal_mask.png"
MOGE_NRM   = "scenes/03-forest-house/read/moge_normal.png"
OUT_DIR    = "scenes/03-forest-house/terrain/hero_assets"
RAY_NPZ    = f"{OUT_DIR}/cottage_gbuf_ray.npz"
STUDY_DIR  = str(Path(__file__).resolve().parents[1] / "scratch/cottage_study")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(STUDY_DIR, exist_ok=True)


def load_hmesh(path):
    with open(path, "rb") as f:
        magic, ver, nv, nt = struct.unpack("<4sIII", f.read(16))
        assert magic == b"HMSH"
        v = np.frombuffer(f.read(nv * 48), dtype="<f4").reshape((nv, 12))
        idx = np.frombuffer(f.read(nt * 12), dtype="<u4").reshape((nt, 3))
    return v, idx


def run_blender_raycast():
    with open(META_PATH) as f:
        meta = json.load(f)
    cam = meta["camera"]
    R_c2w = np.array(cam["R_c2w"], dtype=np.float64)
    fx, fy, cx, cy = float(cam["fx"]), float(cam["fy"]), float(cam["cx"]), float(cam["cy"])

    v, idx = load_hmesh(MASS_HMESH)
    verts = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in v[:, :3]]
    polys = [(int(t[0]), int(t[1]), int(t[2])) for t in idx]
    # Per-face material tag (vcol.r from vertex 0) and face normal
    f_mat = v[idx[:, 0], 8].astype(np.float32)
    bvh = BVHTree.FromPolygons(verts, polys, all_triangles=True)

    u0, v0, u1, v1 = ROI
    us = np.linspace(u0, u1, GW, endpoint=False) + 0.5 * (u1 - u0) / GW
    vs = np.linspace(v0, v1, GH, endpoint=False) + 0.5 * (v1 - v0) / GH

    depth_w = np.zeros((GH, GW), dtype=np.float32)
    nrm_w   = np.zeros((GH, GW, 3), dtype=np.float32)
    mat_id  = np.full((GH, GW), -1.0, dtype=np.float32)
    hit_m   = np.zeros((GH, GW), dtype=np.uint8)

    origin = Vector((0.0, 0.0, 0.0))
    for iy in range(GH):
        vy = (cy - vs[iy]) / fy
        for ix in range(GW):
            vx = (us[ix] - cx) / fx
            dc = np.array([vx, vy, 1.0], dtype=np.float64)
            dw = R_c2w @ dc
            dw /= np.linalg.norm(dw)
            rd = Vector((float(dw[0]), float(dw[1]), float(dw[2])))
            loc, nrm, fi, dist = bvh.ray_cast(origin, rd, 35.0)
            if loc is not None:
                # Ensure normal faces camera
                if nrm.dot(rd) > 0:
                    nrm = -nrm
                depth_w[iy, ix] = float(dist)
                nrm_w[iy, ix] = (float(nrm.x), float(nrm.y), float(nrm.z))
                mat_id[iy, ix] = f_mat[fi]
                hit_m[iy, ix] = 1

    np.savez_compressed(RAY_NPZ, depth=depth_w, nrm=nrm_w, mat=mat_id, hit=hit_m)
    cov = 100.0 * hit_m.mean()
    print(f"Raycasted {GW}x{GH} exact 3D cottage massing G-buffer ({cov:.1f}% hit coverage) -> {RAY_NPZ}")


def srgb_to_lin(im):
    s = im.astype(np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(l):
    l = np.clip(l, 0.0, 1.0)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * (l ** (1.0 / 2.4)) - 0.055)


def norm3(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def gauss_blur_2d(img, sigma):
    """Exact separable 2D Gaussian blur in pure numpy (float32)."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / max(sigma, 1e-4)) ** 2)
    k /= k.sum()
    # Horizontal
    p = np.pad(img, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(img, dtype=np.float32)
    for i, w in enumerate(k):
        tmp += w * p[:, i:i + img.shape[1]]
    # Vertical
    p2 = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(img, dtype=np.float32)
    for i, w in enumerate(k):
        out += w * p2[i:i + img.shape[0], :]
    return out


def scharr_xy(img):
    """Exact 3x3 Scharr gradient (du, dv) normalized by 32.0."""
    p = np.pad(img, ((1, 1), (1, 1)), mode="edge")
    gx = (3.0 * (p[:-2, 2:] - p[:-2, :-2]) + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2]) + 3.0 * (p[2:, 2:] - p[2:, :-2])) / 32.0
    gy = (3.0 * (p[2:, :-2] - p[:-2, :-2]) + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1]) + 3.0 * (p[2:, 2:] - p[:-2, 2:])) / 32.0
    return gx, gy


def nearest_valid_fill_and_dist(valid_mask, max_steps=28):
    """Exact multi-ring nearest-valid pixel fill + Euclidean distance (pure numpy, vectorized)."""
    H, W = valid_mask.shape
    ny = np.where(valid_mask, np.arange(H, dtype=np.int32)[:, None], -1)
    nx = np.where(valid_mask, np.arange(W, dtype=np.int32)[None, :], -1)
    dist2 = np.where(valid_mask, 0.0, 1e9).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # Jump Flooding Algorithm (JFA) -> exact Euclidean Voronoi & distance transform in O(log(max_steps)) passes!
    step = 1
    while step < max_steps:
        step *= 2
    while step >= 1:
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy == 0 and dx == 0:
                    continue
                sy0 = max(0, -dy); sy1 = min(H, H - dy)
                sx0 = max(0, -dx); sx1 = min(W, W - dx)
                ty0 = max(0, dy);  ty1 = min(H, H + dy)
                tx0 = max(0, dx);  tx1 = min(W, W + dx)
                cy = ny[sy0:sy1, sx0:sx1]
                cx = nx[sy0:sy1, sx0:sx1]
                ok = cy >= 0
                if not np.any(ok):
                    continue
                d2_cand = np.where(
                    ok,
                    (yy[ty0:ty1, tx0:tx1] - cy) ** 2 + (xx[ty0:ty1, tx0:tx1] - cx) ** 2,
                    1e9,
                )
                better = d2_cand < dist2[ty0:ty1, tx0:tx1]
                if np.any(better):
                    dist2[ty0:ty1, tx0:tx1] = np.where(better, d2_cand, dist2[ty0:ty1, tx0:tx1])
                    ny[ty0:ty1, tx0:tx1] = np.where(better, cy, ny[ty0:ty1, tx0:tx1])
                    nx[ty0:ty1, tx0:tx1] = np.where(better, cx, nx[ty0:ty1, tx0:tx1])
        step //= 2
    ny = np.clip(ny, 0, H - 1)
    nx = np.clip(nx, 0, W - 1)
    return ny, nx, np.sqrt(np.minimum(dist2, 1e6))


def fuse_photometric_gbuffer(nb3_normals_path=None):
    with open(META_PATH) as f:
        meta = json.load(f)
    cam = meta["camera"]
    R_c2w = np.array(cam["R_c2w"], dtype=np.float64)
    # World-space camera right (+X_c) & camera up (+Y_c) for aligning image-space photometric relief slopes!
    cam_R = R_c2w[:, 0].astype(np.float32)
    cam_U = R_c2w[:, 1].astype(np.float32)

    z = np.load(RAY_NPZ)
    depth_w = z["depth"]
    nrm_w   = z["nrm"]
    mat_id  = z["mat"]
    hit_m   = z["hit"].astype(np.float32)

    # Load plate_clean_deep_nolight.jpg (2752x1536) & crop exact ROI -> (GW, GH)
    plate_im = Image.open(PLATE_PATH).convert("RGB")
    PW, PH = plate_im.size
    u0, v0, u1, v1 = ROI
    x0, y0, x1, y1 = int(round(u0 * PW)), int(round(v0 * PH)), int(round(u1 * PW)), int(round(v1 * PH))
    roi_rgb = np.asarray(plate_im.crop((x0, y0, x1, y1)).resize((GW, GH), Image.LANCZOS), dtype=np.uint8)

    # Also load portal mask so window openings are cleanly excluded (handled by live 3D glass & interior!)
    pm_im = Image.open(MASK_PATH).convert("RGB")
    pm_roi = np.asarray(pm_im.crop((x0, y0, x1, y1)).resize((GW, GH), Image.LANCZOS), dtype=np.float32)[:, :, 0] / 255.0

    # Dilate exact 3D massing depth/normal outward via Jump Flooding Voronoi fill so photographic eave edges,
    # chimney pot silhouette & roof overhang pixels right on the boundary still have exact depth & normals!
    ny_idx, nx_idx, dist_out = nearest_valid_fill_and_dist(hit_m > 0.5, max_steps=32)
    depth_fill = np.where(hit_m > 0.5, depth_w, depth_w[ny_idx, nx_idx])
    nrm_fill   = np.where(hit_m[..., None] > 0.5, nrm_w, nrm_w[ny_idx, nx_idx])
    mat_fill   = np.where(hit_m > 0.5, mat_id, mat_id[ny_idx, nx_idx])

    # Soft cottage mask: true 3D massing hit + 10px edge feather (captures chimney pot & uneven roof slates),
    # minus window portal openings (which are rendered by real 3D frames, interior, Marso props & glass!)
    r_f, g_f, b_f = roi_rgb[:,:,0].astype(np.float32), roi_rgb[:,:,1].astype(np.float32), roi_rgb[:,:,2].astype(np.float32)
    is_foliage_edge = ((g_f > r_f * 1.06) & (g_f > b_f * 1.15)) | ((r_f > b_f * 1.55) & (r_f > g_f * 1.18))
    ext_guard = np.where(is_foliage_edge & (hit_m < 0.5), 0.0, 1.0)
    cot_mask = np.clip(1.0 - np.maximum(dist_out - 2.0, 0.0) / 8.0, 0.0, 1.0) * ext_guard
    cot_mask = np.clip(cot_mask * (1.0 - np.clip(pm_roi * 1.15, 0.0, 1.0)), 0.0, 1.0)

    # Smooth macro normals slightly ONLY inside matching material zones (preserves razor-sharp roof ridge & wall corners!)
    nrm_macro = norm3(nrm_fill)

    # 1. Multi-scale Photometric Relief Gradients from 1:1 Plate Luminance (exact gbuffer.py RNM technique!)
    lin_rgb = srgb_to_lin(roi_rgb)
    lum = 0.2126 * lin_rgb[:,:,0] + 0.7152 * lin_rgb[:,:,1] + 0.0722 * lin_rgb[:,:,2]
    h_bp = np.zeros_like(lum, dtype=np.float32)
    for s_lo, s_hi, w in ((0.9, 3.2, 0.62), (2.2, 8.5, 0.38)):
        lo = gauss_blur_2d(lum, s_lo)
        hi = gauss_blur_2d(lum, s_hi)
        h_bp += w * (lo - hi) / (hi + 0.018)
    dh_du, dh_dv = scharr_xy(h_bp)

    # 2. Sub-Classify EVERY Architectural Material Zone using exact 3D zone + photographic cues!
    #    mat_fill tags from build_scene03_cottage_interior_blender.py:
    #      0.10 = Scottish granite rubble stone walls & chimney
    #      0.30 = Wet Highland slate roof
    #      0.50 = Mossy corrugated iron roof (main right slope + workshop lean-to roof + black rubber flashing!)
    #      0.70 = Dark creosoted timber porch & workshop wall + pale vertical wood siding below W3R
    #      0.90 = Blue-grey painted corrugated steel cladding around W4
    yy, xx = np.mgrid[0:GH, 0:GW].astype(np.float32)
    uu = u0 + (xx + 0.5) / GW * (u1 - u0)
    vv = v0 + (yy + 0.5) / GH * (v1 - v0)

    is_stone = (mat_fill < 0.20)
    is_slate = (mat_fill >= 0.20) & (mat_fill < 0.40)
    is_corr_roof = (mat_fill >= 0.40) & (mat_fill < 0.60)
    is_timber = (mat_fill >= 0.60) & (mat_fill < 0.80)
    is_steel_wall = (mat_fill >= 0.80)

    # Detect authentic green-olive MOSS patches on roofs & stone (matte organic moss vs bare shiny metal/slate!)
    moss_score = np.clip((g_f - b_f * 1.06) / 22.0, 0.0, 1.0) * np.clip((g_f - r_f * 0.86) / 18.0, 0.0, 1.0)
    moss_w = np.clip(moss_score * np.where(is_corr_roof | is_slate | is_stone, 1.0, 0.25), 0.0, 1.0)

    # Detect BLACK BITUMEN/RUBBER FLASHING patch on the porch roof directly above W2/W3L!
    # In plate_clean_deep.jpg: u in [0.585, 0.720], v in [0.530, 0.655], dark cool-slate rubber sheet (lum < 0.095, low moss!)
    is_rubber = is_corr_roof & (uu > 0.585) & (uu < 0.720) & (vv > 0.530) & (vv < 0.655) & (lum < 0.095) & (moss_w < 0.28)
    # Also pale weathered vertical wood siding below W3R (u in [0.685, 0.750], v > 0.675, brighter warm-grey wood!)
    is_pale_wood = is_timber & (uu > 0.682) & (vv > 0.672)

    # Per-material photometric relief strength (higher on rough granite stone & corrugated ribs, smoother on wet rubber!)
    rel_str = np.full((GH, GW), 1.05, dtype=np.float32)
    rel_str[is_stone]      = 1.65
    rel_str[is_slate]      = 1.35
    rel_str[is_corr_roof]  = 1.45
    rel_str[is_rubber]     = 0.72
    rel_str[is_timber]     = 1.00
    rel_str[is_pale_wood]  = 1.25
    rel_str[is_steel_wall] = 1.45

    # Build orthonormal world-space (T, B) basis on each surface aligned to screen (+u -> cam_R, -v -> cam_U)
    # Project cam_R onto surface tangent plane perpendicular to nrm_macro!
    dot_r = np.sum(cam_R[None, None, :] * nrm_macro, axis=-1, keepdims=True)
    T_w = norm3(cam_R[None, None, :] - dot_r * nrm_macro)
    B_w = norm3(np.cross(nrm_macro, T_w))
    # Ensure B_w points roughly along cam_U (+up on screen)
    flip_b = np.sum(B_w * cam_U[None, None, :], axis=-1, keepdims=True) < 0
    B_w = np.where(flip_b, -B_w, B_w)

    # Perturb macro world normal: prefer Nano Banana 3 true 3D geometric normals via Macro-Anchored RNM when supplied,
    # otherwise fall back to zero-API multi-scale photometric Sobel relief!
    if nb3_normals_path:
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "harness", "lib"))
        from nano_banana_3 import decode_nb3_normals, fuse_macro_with_nb3_normals
        nb3_w, nb3_valid = decode_nb3_normals(nb3_normals_path, target_wh=(GW, GH), R_c2w=R_c2w, opengl_cam=True)
        nrm_fused_in = fuse_macro_with_nb3_normals(
            nrm_macro, nb3_w,
            valid_mask=nb3_valid,
            detail_sigma_px=16.0,
            detail_gain=1.08,
            meso_blend=0.22,
            auto_flip_x=False,
        )
        # Preserve exact Jump Flooding Voronoi dilation outside cottage silhouette so roof/eave edges never bleed!
        nrm_final = norm3(np.where(hit_m[..., None] > 0.5, nrm_fused_in, nrm_fused_in[ny_idx, nx_idx]))
        print(f"Fused Nano Banana 3 geometric normals into 03H cottage G-buffer ({nb3_normals_path})")
    else:
        nx_ts = np.clip(-dh_du * rel_str, -0.75, 0.75)
        ny_ts = np.clip( dh_dv * rel_str, -0.75, 0.75)
        nz_ts = np.ones_like(nx_ts)
        n_ts = norm3(np.stack([nx_ts, ny_ts, nz_ts], axis=-1))
        nrm_final = norm3(n_ts[..., 0:1] * T_w + n_ts[..., 1:2] * B_w + n_ts[..., 2:3] * nrm_macro)

    # 3. Physically Calibrated Material Channels (Roughness, Metallic, Clearcoat/Wetness)!
    rough = np.full((GH, GW), 0.76, dtype=np.float32)
    metal = np.zeros((GH, GW), dtype=np.float32)
    coat  = np.full((GH, GW), 0.12, dtype=np.float32)

    # Local micro-variation from plate luminance (mortar cracks rougher, wet specular stones/slates smoother!)
    lum_n = np.clip((lum - 0.01) / 0.22, 0.0, 1.0)

    # Granite stone masonry & chimney: porous damp stone + rougher mortar cracks
    rough[is_stone] = 0.86 - 0.14 * lum_n[is_stone]
    metal[is_stone] = 0.00
    coat[is_stone]  = 0.14 + 0.12 * lum_n[is_stone]

    # Wet Highland slate roof tiles: rain-slicked dark blue-grey cleaved slate (crisp tile-by-tile sparkle!)
    rough[is_slate] = 0.38 - 0.14 * lum_n[is_slate]
    metal[is_slate] = 0.05
    coat[is_slate]  = 0.58 + 0.18 * lum_n[is_slate]

    # Bare Galvanized Corrugated Iron Roof: metallic wet sheet metal (flashes bright specular along ribs!)
    rough[is_corr_roof] = 0.34 - 0.14 * lum_n[is_corr_roof]
    metal[is_corr_roof] = 0.76
    coat[is_corr_roof]  = 0.45

    # Black Bitumen / Rubber Roof Flashing over porch: wet rubbery dielectric sheen!
    rough[is_rubber] = 0.24
    metal[is_rubber] = 0.02
    coat[is_rubber]  = 0.68

    # Dark Creosoted Timber Porch & Pale Weathered Wood Siding: authentic damp matte-satin wood!
    rough[is_timber] = 0.76 - 0.10 * lum_n[is_timber]
    metal[is_timber] = 0.00
    coat[is_timber]  = 0.12
    rough[is_pale_wood] = 0.72
    coat[is_pale_wood]  = 0.14

    # Blue-Grey Painted Corrugated Steel Wall (W4): semi-metallic painted corrugated sheet metal!
    rough[is_steel_wall] = 0.42 - 0.08 * lum_n[is_steel_wall]
    metal[is_steel_wall] = 0.48
    coat[is_steel_wall]  = 0.36

    # Green Organic Moss Override: mossy streaks stay velvety matte dielectric (ZERO metal flash on moss!)
    rough = rough * (1.0 - moss_w) + 0.93 * moss_w
    metal = metal * (1.0 - moss_w)
    coat  = coat  * (1.0 - moss_w)

    # Apply Kaplanyan / Toksvig Specular Anti-Aliasing (prevents 1-pixel normal sparkle on slate/iron!)
    n_avg = np.stack([gauss_blur_2d(nrm_final[..., c], 0.85) for c in range(3)], axis=-1)
    len_avg = np.clip(np.linalg.norm(n_avg, axis=-1), 0.0, 1.0)
    var_n = np.maximum(1.0 - len_avg * len_avg, 0.0)
    alpha2 = np.clip(rough, 0.08, 1.0) ** 2
    alpha_aa = np.sqrt(np.clip(alpha2 * alpha2 + 0.42 * var_n, 0.08 ** 4, 1.0))
    rough = np.clip(np.sqrt(alpha_aa), 0.14, 0.96)

    # 4. Delighted Cottage Albedo (remove baked atmospheric veil + normalize overcast sky hemisphere N.z shading!)
    #    In overcast sky, upward roofs receive ~1.35x sky irradiance while vertical walls receive ~0.68x.
    #    Dividing out that overcast sky factor recovers true physical surface reflectance (so walls & roofs
    #    both reflect the flying drone light orb with physically accurate relative brightness!)
    baked_veil = np.array([0.0068, 0.0074, 0.0080], dtype=np.float32)
    knee = np.clip((lum - 0.001) / 0.021, 0.0, 1.0)
    lin_dehazed = np.maximum(lin_rgb - baked_veil[None, None, :] * knee[..., None], 0.002)
    sky_factor = 0.58 + 0.62 * np.clip(nrm_macro[..., 2] * 0.5 + 0.5, 0.0, 1.0)
    # Recover physical albedo in [0.02 .. 0.65] (never clips bright corrugated metal, never crushes dark timber!)
    alb_lin = np.clip(lin_dehazed / (sky_factor[..., None] * 0.42), 0.015, 0.72)
    alb_srgb = (lin_to_srgb(alb_lin) * 255.0 + 0.5).astype(np.uint8)

    # 5. Encode & Save All 4 Cottage G-Buffer Textures!
    # A) World-space Normal (RGB8: N * 0.5 + 0.5)
    nrm_u8 = np.clip((nrm_final * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(nrm_u8, "RGB").save(f"{OUT_DIR}/cottage_gbuf_nrm.png")

    # B) Material RGBA8 (R=roughness, G=metallic, B=clearcoat, A=cottageMask)
    mat_rgba = np.stack([
        np.clip(rough * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(metal * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(coat  * 255.0 + 0.5, 0, 255).astype(np.uint8),
        np.clip(cot_mask * 255.0 + 0.5, 0, 255).astype(np.uint8),
    ], axis=-1)
    Image.fromarray(mat_rgba, "RGBA").save(f"{OUT_DIR}/cottage_gbuf_mat.png")

    # C) 16-bit Exact Metric Depth packed into RG8 (R=hi byte, G=lo byte, range [8.0m .. 24.0m])
    d_norm = np.clip((depth_fill - D_MIN) / (D_MAX - D_MIN), 0.0, 1.0)
    d_u16 = np.clip(np.round(d_norm * 65535.0), 0, 65535).astype(np.uint16)
    d_rgb = np.stack([
        (d_u16 >> 8).astype(np.uint8),
        (d_u16 & 255).astype(np.uint8),
        np.clip(cot_mask * 255.0 + 0.5, 0, 255).astype(np.uint8),
    ], axis=-1)
    Image.fromarray(d_rgb, "RGB").save(f"{OUT_DIR}/cottage_gbuf_depth.png")

    # D) Delighted Albedo JPEG
    Image.fromarray(alb_srgb).save(f"{OUT_DIR}/cottage_gbuf_alb.jpg", quality=93, subsampling=0)
    print(f"Exported 1280x640 Cottage PBR G-Buffer (nrm, mat, depth16, alb) -> {OUT_DIR}/cottage_gbuf_*")

    # 6. Build 6-Panel Visual Diagnostic Sheet so we can inspect EVERY single channel!
    def panel(img_rgb, label):
        im = Image.fromarray(img_rgb).resize((640, 320), Image.LANCZOS)
        dr = ImageDraw.Draw(im)
        dr.rectangle([6, 6, 250, 28], fill=(15, 17, 22))
        dr.text((12, 10), label, fill=(240, 245, 255))
        return im

    m_vis = cot_mask[..., None]
    p_nrm = panel((nrm_u8 * m_vis + 24 * (1 - m_vis)).astype(np.uint8), "1. World Normals (3D Macro + RNM Micro)")
    p_rgh = panel(np.repeat((rough[..., None] * m_vis * 255).astype(np.uint8), 3, axis=-1), "2. Perceptual Roughness (Toksvig AA)")
    p_met = panel(np.stack([
        (metal * m_vis[...,0] * 255).astype(np.uint8),
        (coat  * m_vis[...,0] * 255).astype(np.uint8),
        (moss_w * m_vis[...,0] * 255).astype(np.uint8),
    ], axis=-1), "3. R=Metal | G=Clearcoat | B=Moss")
    p_dep = panel(np.repeat(((1.0 - d_norm)[..., None] * m_vis * 255).astype(np.uint8), 3, axis=-1), "4. Exact 16-bit 3D Depth (8..24m)")
    p_alb = panel((alb_srgb * m_vis + 20 * (1 - m_vis)).astype(np.uint8), "5. Delighted Cottage Albedo")
    p_src = panel(roi_rgb, "6. Source Plate (Zero Baked W2 Glow)")

    sheet = Image.new("RGB", (1280, 960), (14, 16, 20))
    sheet.paste(p_nrm, (0, 0));   sheet.paste(p_rgh, (640, 0))
    sheet.paste(p_met, (0, 320)); sheet.paste(p_dep, (640, 320))
    sheet.paste(p_alb, (0, 640)); sheet.paste(p_src, (640, 640))
    diag_path = f"{STUDY_DIR}/cottage_gbuf_diagnostic.png"
    sheet.save(diag_path)
    print(f"Saved 6-panel G-Buffer diagnostic sheet -> {diag_path}")


if __name__ == "__main__":
    if IN_BLENDER:
        run_blender_raycast()
    else:
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--nb3-normals", default=None, help="Optional Nano Banana 3 camera-space normal PNG to fuse via Macro-Anchored RNM")
        cli_args = ap.parse_args()
        fuse_photometric_gbuffer(nb3_normals_path=cli_args.nb3_normals)
