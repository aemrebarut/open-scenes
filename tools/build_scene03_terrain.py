#!/usr/bin/env python3
"""Build Scene 03 (Scottish Highland Forest House) Camera-Calibrated Terrain Topology,
4-Layer Full-PBR Ground Splat Textures, Rainwater Puddle & Wetness/Canopy-AO Maps,
and Ecological Biome Scatter Plan.

Inputs:
  - scenes/03-forest-house/proxy/site/site_dem_clean.npz
  - scenes/03-forest-house/proxy/site/site_spec.json
  - Full-PBR seamless ground assets (Marso + CC0 Polyhaven)

Outputs (scenes/03-forest-house/terrain/):
  - terrain_pack.bin       : compact GPU vertex (pos3, nrm3, uv2) + uint32 index buffer
  - terrain_meta.json      : exact metric extents, camera matrices, cottage/trunk/sapling anchors
  - L0_duff_{alb,nrm,rh}   : Layer 0 — Scottish spruce-needle duff & humus (1024x1024)
  - L1_russet_{alb,nrm,rh} : Layer 1 — Highland russet dead-bracken litter (1024x1024)
  - L2_moss_{alb,nrm,rh}   : Layer 2 — Damp Highland cushion moss (1024x1024)
  - L3_track_{alb,nrm,rh}  : Layer 3 — Wet peat mud & slate-gravel track (1024x1024)
  - splat_rgba.png         : 512x512 4-layer ground pattern weights (R=duff, G=russet, B=moss, A=track)
  - wet_ao_rgba.png        : 512x512 (R=wetness, G=puddle_mask, B=canopy_ao, A=known_mask)
  - biome_scatter.json     : grounded ecological Poisson-disk instances for Step 3 assembly
  - blueprint_topdown.png  : diagnostic top-down map of topology + splat + puddles + scatter
"""
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "scenes/03-forest-house/proxy/site"
OUT_DIR = ROOT / "scenes/03-forest-house/terrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def value_noise_2d(h: int, w: int, scale_x: float, scale_y: float, seed: int) -> np.ndarray:
    """Smooth periodic-friendly 2D fBM base octave via bilinear upsampling of random lattice."""
    rng = np.random.default_rng(seed)
    gh = max(4, int(round(scale_y)))
    gw = max(4, int(round(scale_x)))
    grid = rng.uniform(0.0, 1.0, size=(gh, gw)).astype(np.float32)
    img = Image.fromarray(np.round(grid * 255).astype(np.uint8))
    up = np.asarray(img.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    return np.clip(up, 0.0, 1.0)


def fbm_2d(h: int, w: int, base_x: float, base_y: float, octaves: int = 4, seed: int = 10) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    tot = 0.0
    for o in range(octaves):
        f = 2.0 ** o
        acc += amp * value_noise_2d(h, w, base_x * f, base_y * f, seed + o * 97)
        tot += amp
        amp *= 0.5
    return acc / max(tot, 1e-6)


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def blur_f32(arr: np.ndarray, radius: float) -> np.ndarray:
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-7:
        return arr.copy()
    u8 = np.round(np.clip((arr - mn) / (mx - mn), 0.0, 1.0) * 255.0).astype(np.uint8)
    b = np.asarray(Image.fromarray(u8).filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.float32) / 255.0
    return mn + b * (mx - mn)


def cam_to_world(p_cam: list[float], R_c2w: np.ndarray) -> np.ndarray:
    return (R_c2w @ np.array(p_cam, dtype=np.float64))


def point_to_polyline_dist(X: np.ndarray, Y: np.ndarray, pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute unsigned distance (m) and signed lateral offset (m) from grid (X, Y) to polyline."""
    best_d2 = np.full_like(X, 1e9, dtype=np.float32)
    best_side = np.zeros_like(X, dtype=np.float32)
    for i in range(len(pts_xy) - 1):
        ax, ay = float(pts_xy[i, 0]), float(pts_xy[i, 1])
        bx, by = float(pts_xy[i + 1, 0]), float(pts_xy[i + 1, 1])
        abx, aby = bx - ax, by - ay
        ab2 = abx * abx + aby * aby + 1e-8
        t = np.clip(((X - ax) * abx + (Y - ay) * aby) / ab2, 0.0, 1.0)
        px = ax + t * abx
        py = ay + t * aby
        dx = X - px
        dy = Y - py
        d2 = dx * dx + dy * dy
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            # Signed perpendicular distance using left normal (-aby, abx) / |ab|
            inv_l = 1.0 / math.sqrt(ab2)
            side = (dx * (-aby) + dy * abx) * inv_l
            best_side[better] = side[better]
    return np.sqrt(best_d2), best_side


def build_pbr_layers():
    """Build 4 calibrated 2048x2048 seamless full-PBR ground layers matched to plate.jpg's
    deep rain-soaked Scottish peat/needle humus, russet litter, damp cushion moss & wet slate mud."""
    SZ = (2048, 2048)
    mat_floor = ROOT / "scenes/03-forest-house/assets/materials_v2/scottish_floor_seamless"
    mat_l2 = ROOT / "scenes/03-forest-house/botany_v2/habitat_cc0/forest_leaves_02"
    mat_l3 = ROOT / "scenes/03-forest-house/botany_v2/habitat_cc0/forest_leaves_03"
    mat_rock = ROOT / "scenes/03-forest-house/botany_v2/habitat_cc0/mossy_rock"

    def load_rgb(p: Path) -> np.ndarray:
        return np.asarray(Image.open(p).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    def load_gray(p: Path) -> np.ndarray:
        im = Image.open(p)
        arr = np.asarray(im)
        if arr.dtype == np.uint16 or im.mode.startswith("I"):
            f = arr.astype(np.float32) / 65535.0
            im_f = Image.fromarray(f, mode="F").resize(SZ, Image.Resampling.BILINEAR)
            return np.clip(np.asarray(im_f, dtype=np.float32), 0.0, 1.0)
        return np.asarray(im.convert("L").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    def boost_nrm(nrm01: np.ndarray, gain: float) -> np.ndarray:
        nx = np.clip((nrm01[:, :, 0] * 2.0 - 1.0) * gain, -0.88, 0.88)
        ny = np.clip((nrm01[:, :, 1] * 2.0 - 1.0) * gain, -0.88, 0.88)
        nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.12, 1.0))
        return np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1)

    def save_layer(prefix: str, alb_srgb: np.ndarray, nrm01: np.ndarray, rough: np.ndarray, height: np.ndarray, ao: np.ndarray):
        Image.fromarray(np.round(np.clip(alb_srgb, 0, 1) * 255).astype(np.uint8)).save(OUT_DIR / f"{prefix}_alb.jpg", quality=92)
        Image.fromarray(np.round(np.clip(nrm01, 0, 1) * 255).astype(np.uint8)).save(OUT_DIR / f"{prefix}_nrm.png", optimize=True)
        rh = np.stack([np.clip(rough, 0.05, 0.98), np.clip(height, 0, 1), np.clip(ao, 0.12, 1)], axis=-1)
        Image.fromarray(np.round(rh * 255).astype(np.uint8)).save(OUT_DIR / f"{prefix}_rh.png", optimize=True)
        m = (alb_srgb * 255).mean(axis=(0, 1))
        print(f"  PBR {prefix:10s}: mean sRGB=({m[0]:4.1f},{m[1]:4.1f},{m[2]:4.1f}) rough={rough.mean():.2f} h_std={height.std():.2f}")

    # --- Layer 0: Deep Rain-Soaked Scottish Spruce-Needle Duff & Dark Peat Humus ---
    f_alb = load_rgb(mat_floor / "albedo.png")
    f_nrm = load_rgb(mat_floor / "normal.png")
    f_rgh = load_gray(mat_floor / "roughness.png")
    f_dsp = load_gray(mat_floor / "displacement.png")
    # Deepen wet peat hollows & sharpen pine-needle micro-contrast (matching plate.jpg dark forest floor!)
    f_lin = np.power(np.clip(f_alb, 1e-4, 1.0), 2.2)
    f_ao = np.clip(0.24 + 0.86 * (f_dsp ** 1.15), 0.18, 1.0)
    f_lin *= np.array([0.48, 0.44, 0.39], dtype=np.float32)[None, None, :] * f_ao[:, :, None]
    f_srgb = np.power(np.clip(f_lin, 0, 1), 1.0 / 2.2)
    # Wet hollows glossy (0.28..0.44), raised needle/twig tops crisply rougher (0.54..0.78) -> NO uniform plastic sheen!
    f_rgh_wet = np.clip(0.32 + 0.44 * f_dsp + 0.16 * f_rgh, 0.24, 0.88)
    save_layer("L0_duff", f_srgb, boost_nrm(f_nrm, 1.65), f_rgh_wet, f_dsp, f_ao)

    # --- Layer 1: Wet Highland Russet Dead-Bracken & Dark Litter (forest_leaves_02 + 03) ---
    l2_alb = load_rgb(mat_l2 / "albedo.jpg")
    l2_nrm = load_rgb(mat_l2 / "normal.jpg")
    l2_rgh = load_gray(mat_l2 / "roughness.jpg")
    l2_dsp = load_gray(mat_l2 / "disp.jpg")
    l3_alb = load_rgb(mat_l3 / "albedo.jpg")
    l3_nrm = load_rgb(mat_l3 / "normal.jpg")
    l3_dsp = load_gray(mat_l3 / "disp.jpg")

    r_lin = 0.58 * np.power(np.clip(l2_alb, 1e-4, 1), 2.2) + 0.42 * np.power(np.clip(l3_alb, 1e-4, 1), 2.2)
    r_lum = 0.2126 * r_lin[:, :, 0] + 0.7152 * r_lin[:, :, 1] + 0.0722 * r_lin[:, :, 2]
    # Rain-darkened Scottish mahogany-russet dead bracken litter (deep rich dark crevices!)
    rus_lin = np.empty_like(r_lin)
    rus_lin[:, :, 0] = (r_lin[:, :, 0] * 0.66 + r_lum * 0.16) * 0.34
    rus_lin[:, :, 1] = (r_lin[:, :, 1] * 0.48 + r_lum * 0.14) * 0.25
    rus_lin[:, :, 2] = (r_lin[:, :, 2] * 0.44 + r_lum * 0.15) * 0.22
    r_dsp = np.clip(0.55 * l2_dsp + 0.45 * l3_dsp, 0, 1)
    r_ao = np.clip(0.24 + 0.85 * (r_dsp ** 1.15), 0.18, 1.0)
    rus_srgb = np.power(np.clip(rus_lin * r_ao[:, :, None], 0, 1), 1.0 / 2.2)
    r_nrm = boost_nrm(np.clip(0.55 * l2_nrm + 0.45 * l3_nrm, 0, 1), 1.70)
    r_rgh_wet = np.clip(0.36 + 0.38 * r_dsp + 0.16 * l2_rgh, 0.28, 0.88)
    save_layer("L1_russet", rus_srgb, r_nrm, r_rgh_wet, r_dsp, r_ao)

    # --- Layer 2: Deep Velvety Wet Highland Cushion Moss ---
    rk_alb = load_rgb(mat_rock / "albedo.jpg")
    rk_nrm = load_rgb(mat_rock / "normal.jpg")
    rk_rgh = load_gray(mat_rock / "roughness.jpg")
    rk_dsp = load_gray(mat_rock / "disp.jpg")

    m_lin = np.power(np.clip(rk_alb, 1e-4, 1), 2.2)
    f_lin_raw = np.power(np.clip(f_alb, 1e-4, 1.0), 2.2)
    moss_mix = 0.55 * f_lin_raw + 0.45 * m_lin
    mm_lum = 0.2126 * moss_mix[:, :, 0] + 0.7152 * moss_mix[:, :, 1] + 0.0722 * moss_mix[:, :, 2]
    moss_lin = np.empty_like(moss_mix)
    moss_lin[:, :, 0] = (moss_mix[:, :, 0] * 0.44 + mm_lum * 0.30) * 0.38
    moss_lin[:, :, 1] = (moss_mix[:, :, 1] * 0.62 + mm_lum * 0.34) * 0.58
    moss_lin[:, :, 2] = (moss_mix[:, :, 2] * 0.30 + mm_lum * 0.16) * 0.28
    m_dsp = np.clip(0.55 * rk_dsp + 0.45 * f_dsp, 0, 1)
    m_ao = np.clip(0.30 + 0.78 * m_dsp, 0.22, 1.0)
    moss_srgb = np.power(np.clip(moss_lin * m_ao[:, :, None], 0, 1), 1.0 / 2.2)
    m_nrm = boost_nrm(np.clip(0.55 * rk_nrm + 0.45 * f_nrm, 0, 1), 1.65)
    save_layer("L2_moss", moss_srgb, m_nrm, np.clip(0.52 + 0.32 * rk_rgh, 0.44, 0.90), m_dsp, m_ao)

    # --- Layer 3: Wet Peat Mud & Highland Slate-Gravel Track (mossy_rock dark slate + peat) ---
    # Plate target: dark wet slate-mud p20=[14,11,15] with damp gravel pebbles up to ~55-70
    t_lin = np.power(np.clip(rk_alb, 1e-4, 1), 2.2)
    t_lum = 0.2126 * t_lin[:, :, 0] + 0.7152 * t_lin[:, :, 1] + 0.0722 * t_lin[:, :, 2]
    # Desaturate completely into cold wet Highland slate-peat mud (subtle cool purple-brown slate!)
    trk_lin = np.empty_like(t_lin)
    trk_lin[:, :, 0] = (t_lum * 0.78 + t_lin[:, :, 0] * 0.22) * 0.30
    trk_lin[:, :, 1] = (t_lum * 0.78 + t_lin[:, :, 1] * 0.22) * 0.27
    trk_lin[:, :, 2] = (t_lum * 0.78 + t_lin[:, :, 2] * 0.22) * 0.28
    # Keep pebble tops slightly lighter grey-slate, muddy hollows deep dark peat
    t_dsp = np.clip(rk_dsp, 0, 1)
    pebble = smoothstep(0.45, 0.82, t_dsp)
    trk_lin *= (0.55 + 0.85 * pebble)[:, :, None]
    t_ao = np.clip(0.38 + 0.65 * t_dsp, 0.25, 1.0)
    trk_srgb = np.power(np.clip(trk_lin, 0, 1), 1.0 / 2.2)
    # Wet mud is glossy (0.20..0.38), gravel tops slightly rougher (0.42..0.55)
    t_rgh = np.clip(0.22 + 0.32 * pebble + 0.12 * rk_rgh, 0.18, 0.65)
    save_layer("L3_track", trk_srgb, rk_nrm, t_rgh, t_dsp, t_ao)


def main():
    print("=== Building Scene 03 Terrain Topology, 4-Layer Ground PBR & Biome Scatter ===")
    dem = np.load(SITE_DIR / "site_dem_clean.npz")
    spec = json.loads((SITE_DIR / "site_spec.json").read_text())

    dem_z_raw = dem["dem_z"].astype(np.float32)       # (256, 168) -> (Ny, Nx)
    rut_raw = dem["rut_mask"].astype(np.float32)      # (256, 168)
    known_raw = dem["known_mask"].astype(np.float32)  # (256, 168)
    ox_raw, oy_raw = float(dem["origin_xy"][0]), float(dem["origin_xy"][1])
    cell_raw = float(dem["cell_m"])
    R_c2w = dem["R_c2w"].astype(np.float64)
    K = dem["K"].astype(np.float64)

    Ny_raw, Nx_raw = dem_z_raw.shape
    ext_x_raw = (Nx_raw - 1) * cell_raw   # 41.75 m  ([-22 .. +19.75])
    ext_y_raw = (Ny_raw - 1) * cell_raw   # 63.75 m  ([+2  .. +65.75])

    # Extended Highland Glen bounds: covers the ENTIRE camera frustum including the
    # right-hand forested spruce/birch ridge (+15..+46m) and far misty glen slope (+65..+84m)!
    ox, oy = -32.0, 1.5
    ext_x, ext_y = 78.0, 82.5             # X in [-32 .. +46], Y in [1.5 .. 84.0]
    NX, NY = 320, 340                     # ~0.24m spacing, 108,800 verts, 216,282 tris (60 FPS!)

    def sample_raw_grid(a: np.ndarray, Xq: np.ndarray, Yq: np.ndarray, clamp_val=None) -> np.ndarray:
        fx = (Xq - ox_raw) / ext_x_raw * (a.shape[1] - 1)
        fy = (Yq - oy_raw) / ext_y_raw * (a.shape[0] - 1)
        in_b = (fx >= 0) & (fx <= a.shape[1] - 1) & (fy >= 0) & (fy <= a.shape[0] - 1)
        fx_c = np.clip(fx, 0, a.shape[1] - 1.001)
        fy_c = np.clip(fy, 0, a.shape[0] - 1.001)
        x0 = np.floor(fx_c).astype(np.int32)
        y0 = np.floor(fy_c).astype(np.int32)
        x1 = np.minimum(x0 + 1, a.shape[1] - 1)
        y1 = np.minimum(y0 + 1, a.shape[0] - 1)
        tx = fx_c - x0
        ty = fy_c - y0
        val = (
            a[y0, x0] * (1 - tx) * (1 - ty)
            + a[y0, x1] * tx * (1 - ty)
            + a[y1, x0] * (1 - tx) * ty
            + a[y1, x1] * tx * ty
        ).astype(np.float32)
        if clamp_val is not None:
            val = np.where(in_b, val, clamp_val).astype(np.float32)
        return val

    xs_m = np.linspace(ox, ox + ext_x, NX, dtype=np.float32)
    ys_m = np.linspace(oy, oy + ext_y, NY, dtype=np.float32)
    X, Y = np.meshgrid(xs_m, ys_m)  # (NY, NX)

    # First smooth monocular tree-occlusion step seams on the raw DEM itself
    z_raw_sm = blur_f32(dem_z_raw, radius=6.0)
    k_raw_b = blur_f32(known_raw, radius=4.0)
    k_raw_edge = np.clip(4.0 * k_raw_b * (1.0 - k_raw_b), 0.0, 1.0)
    dem_z_clean = dem_z_raw * (1.0 - k_raw_edge * 0.85) + z_raw_sm * (k_raw_edge * 0.85)
    dem_z_clean = dem_z_clean * (0.28 + 0.72 * k_raw_b) + z_raw_sm * (0.72 * (1.0 - k_raw_b))
    dem_z_clean = 0.50 * dem_z_clean + 0.50 * blur_f32(dem_z_clean, radius=2.5)

    Z_core = sample_raw_grid(dem_z_clean, X, Y)
    rut_dem = sample_raw_grid(rut_raw, X, Y, clamp_val=0.0)
    known = sample_raw_grid(known_raw, X, Y, clamp_val=0.0)

    # =========================================================================
    # TRUE TWO-SIDED HIGHLAND GLEN GEOMORPHOLOGY (matching user sketch IMG_2784!):
    #   - Curved valley trough / slope-reversal crease Y_trough(X) runs just behind
    #     the sweeping track & stone cottage:
    #       * THIS SIDE (Y < Y_trough): camera -> FG bank -> muddy track -> flat cottage pad,
    #         sloping DOWNHILL toward the valley trough (Z ~ -2.0m -> -5.2m -> -6.0m).
    #       * SLOPE REVERSES at Y = Y_trough(X) (damp misty glen floor trough!).
    #       * OTHER SIDE (Y > Y_trough): opposite wooded Highland hillside rising UP
    #         (steeper & closer on the right where silver birches & tall spruces climb,
    #          wider & softer toward left-center so distant misty ridge shows above pines!).
    # =========================================================================
    n_ridge = fbm_2d(NY, NX, 4.5, 5.0, octaves=4, seed=811)
    n_flank = fbm_2d(NY, NX, 9.0, 10.0, octaves=3, seed=919)

    # Smooth curving valley trough Y_trough(X) offset cleanly ~5-7m behind the cottage back wall
    # & turnaround apron (matching user redline — generous mossy backyard buffer before the gully drop!)
    tx_knots = np.array([-34.0, -24.0, -14.0, -4.0,  6.0, 14.0, 24.0, 36.0, 48.0], dtype=np.float32)
    ty_knots = np.array([ 15.5,  19.5,  24.2, 29.5, 31.2, 29.0, 25.0, 22.0, 20.5], dtype=np.float32)
    Y_trough = np.interp(X, tx_knots, ty_knots).astype(np.float32)
    Y_trough = blur_f32(Y_trough, radius=4.0)

    # Signed cross-valley distance s: negative = THIS side (road & house), positive = OTHER side (tall trees!)
    s_val = Y - Y_trough

    # Sunken Highland drainage burn / valley floor strictly BELOW the cottage bench (-5.21m)!
    # Follows the exact Scottish glen drop:
    #   - Far-left glen behind trunks & cables (X < -7m): deep valley floor (Z ~ -11.4..-10.0m) so grounded
    #     opposite-side Sitka spruces stay low along the bottom power-wire line!
    #   - Center-left behind utility pole (X = -5..+3m): rises smoothly to Z ~ -8.2..-7.2m!
    #   - Right hillside behind workshop & birches (X > +8m): climbs steeply up to Z ~ -2..+6m!
    left_valley_w = 1.0 - smoothstep(-2.0, 14.0, X)
    far_left_drop = 1.0 - smoothstep(-10.5, -5.0, X)
    gully_carve = np.exp(-0.5 * (s_val / 3.2) ** 2) * 1.15
    Z_trough = (
        -6.75
        - 2.25 * left_valley_w
        - 1.45 * far_left_drop
        - 0.025 * np.clip(X + 6.0, -24.0, 32.0) * 0.35
        + (n_ridge - 0.5) * 0.35
        - gully_carve
    )

    # THIS SIDE (s < 0): calibrated foreground DEM sloping downhill to the raised cottage bench (-5.21m),
    # then dipping cleanly down the back bank into the sunken drainage burn (s = 0)!
    near_trough = smoothstep(-5.5, 0.4, s_val)
    Z_near = Z_core * (1.0 - near_trough) + Z_trough * near_trough

    # OTHER SIDE (s > 0): True 3D Highland wooded ridge (NOT an infinite rising wall!):
    #   1. On the FAR-LEFT valley (X < -8m), stays gently lowered (H_crest ~ 1.9m -> Z ~ -9.0m)
    #      so lush diverse Sitkas fill the lower-cable treeline band cleanly beneath the misty mountain!
    #   2. Behind the utility pole (X ~ -4..+3m), rises gently (H_crest ~ 2.4m -> Z ~ -7.2m)
    #   3. On the RIGHT hillside behind the workshop (X > +8m), sweeps steeply UP (H_crest ~ 13.8m -> Z ~ +6.5m)
    right_w = smoothstep(2.0, 24.0, X)
    H_crest = (2.4 - 0.5 * far_left_drop) + 11.4 * right_w
    s_peak  = 22.0 - 3.0 * right_w           # crest distance past drainage gully (~19m right -> 22m left)
    s_pos = np.maximum(s_val, 0.0)
    u_r = s_pos / np.maximum(s_peak, 6.0)
    # Smooth C1 ridge cross-section: rises from 0 at s=0 to 1.0 at s=s_peak, then rolls BACK DOWN on the far side!
    ridge_bell = (u_r ** 1.30) * np.exp(1.30 * (1.0 - u_r))
    # Gentle continuous far-side glen descent beyond the ridge crest toward the distant mountain valley
    far_drop = 0.16 * np.maximum(s_pos - s_peak, 0.0) * (1.0 - 0.30 * right_w)
    opp_undul = ((n_ridge - 0.48) * 1.5 + (n_flank - 0.5) * 0.65) * smoothstep(2.0, 12.0, s_pos)
    Z_far = Z_trough + H_crest * ridge_bell - far_drop + opp_undul

    # Smooth C1 transition across the sunken drainage burn s = 0
    opp_blend = smoothstep(-2.4, 2.4, s_val)
    Z = Z_near * (1.0 - opp_blend) + Z_far * opp_blend
    # Keep far-left foreground bank smooth outside core DEM
    out_L = np.maximum(-19.5 - X, 0.0) * (1.0 - opp_blend)
    Z += 0.10 * out_L
    Z = 0.62 * Z + 0.38 * blur_f32(Z, radius=2.2)

    # Convert site_spec cylinders (cam -> world)
    trunks_w = []
    pole_w = None
    for c in spec["cylinders"]:
        bw = cam_to_world(c["base_cam"], R_c2w)
        tw = cam_to_world(c["top_cam"], R_c2w)
        rec = {
            "name": c["name"],
            "base_w": bw.round(4).tolist(),
            "top_w": tw.round(4).tolist(),
            "radius_base_m": float(c["radius_base_m"]),
            "radius_top_m": float(c["radius_top_m"]),
            "height_m": float(c["height_m"]),
        }
        if "pole" in c["name"]:
            pole_w = rec
        else:
            trunks_w.append(rec)

    sapling_w = spec["sapling"]
    cot = spec["cottage_3d"]
    pad_z = float(cot["pad_z"])
    u_ax = np.array(cot["u_ax"][:2], dtype=np.float32)
    v_ax = np.array(cot["v_ax"][:2], dtype=np.float32)
    # Exact orthogonal front-left corner derived directly from ridge_p0 + half_span * v_ax!
    ridge_p0 = np.array(cot["ridge_p0_w"][:2], dtype=np.float32)
    fl_base = ridge_p0 + float(cot["half_span_m"]) * v_ax
    # Cottage local coordinates (cu along ridge 0..8.77m, cv: -4.76m..0 = main cottage, 0..+2.55m = front workshop!)
    dX_c = X - fl_base[0]
    dY_c = Y - fl_base[1]
    cu = dX_c * u_ax[0] + dY_c * u_ax[1]
    cv = dX_c * v_ax[0] + dY_c * v_ax[1]
    # Main cottage rectangle + front workshop wing
    in_main = (cu >= -0.3) & (cu <= cot["ridge_len_m"] + 0.3) & (cv >= -2.0 * cot["half_span_m"] - 0.3) & (cv <= 0.35)
    in_ws = (cu >= cot["ws_start_u_m"] - 0.25) & (cu <= cot["ws_end_u_m"] + 0.25) & (cv >= 0.0) & (cv <= cot["ws_protrude_m"] + 0.3)
    cottage_mask = blur_f32((in_main | in_ws).astype(np.float32), radius=3.0)
    # Yard apron immediately around cottage front/left (for damp gravel/grass verge)
    in_yard = (cu >= -2.4) & (cu <= cot["ridge_len_m"] + 1.8) & (cv >= -2.0 * cot["half_span_m"] - 1.5) & (cv <= cot["ws_protrude_m"] + 3.2)
    yard_mask = blur_f32(in_yard.astype(np.float32), radius=6.0) * (1.0 - cottage_mask)

    # Natural Scottish track spline staying strictly on THIS side of the valley trough:
    # Enters along plate.jpg's visible left muddy ruts (-20..-9), sweeps smoothly to the
    # left chimney gable & house door (-2.5, 20.0) into a small vehicle turnaround apron —
    # NEVER crossing the valley crease onto the opposite forested hillside!
    ctrl_pts = np.array([
        [-20.5, 12.6],
        [-17.2, 14.8],
        [-14.0, 16.5],
        [-10.8, 17.7],
        [ -7.4, 18.6],
        [ -4.5, 19.4],
        [ -2.2, 20.2],
    ], dtype=np.float32)
    # Catmull-Rom smooth subdivision (72 pts along the natural sweeping contour track)
    track_samples = []
    for i in range(len(ctrl_pts) - 1):
        p0 = ctrl_pts[max(0, i - 1)]
        p1 = ctrl_pts[i]
        p2 = ctrl_pts[i + 1]
        p3 = ctrl_pts[min(len(ctrl_pts) - 1, i + 2)]
        for k in range(9):
            t = k / 9.0
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            track_samples.append(pt)
    track_samples.append(ctrl_pts[-1])
    track_full = np.array(track_samples, dtype=np.float32)
    track_dist, track_side = point_to_polyline_dist(X, Y, track_full)

    # Small organic vehicle turnaround apron beside the left gable/door (centered ~(-2.6, 19.6), ~3.2m radius)
    turn_d = np.hypot((X + 2.6) / 3.4, (Y - 19.6) / 2.9)
    turn_apron = (1.0 - smoothstep(0.65, 1.18, turn_d)) * (1.0 - cottage_mask) * (1.0 - smoothstep(-1.5, 1.5, s_val))

    # Track corridor + turnaround apron (ruts fade cleanly as track opens into the gravel turning pad!)
    track_corridor = np.clip(np.maximum(1.0 - smoothstep(1.10, 2.25, track_dist), turn_apron * 0.92), 0.0, 1.0)
    rut_fade_end = 1.0 - smoothstep(0.0, 0.85, turn_apron)
    # Twin tire ruts at lateral offsets ±0.72m (Defender wheelbase width ~1.44m), fading into turnaround pad
    rut_L = np.exp(-0.5 * ((track_side - 0.72) / 0.27) ** 2)
    rut_R = np.exp(-0.5 * ((track_side + 0.72) / 0.27) ** 2)
    twin_ruts = np.clip((rut_L + rut_R) * (1.0 - smoothstep(1.25, 1.85, track_dist)) * (0.25 + 0.75 * rut_fade_end), 0.0, 1.0)
    center_berm = np.exp(-0.5 * (track_side / 0.34) ** 2) * (1.0 - smoothstep(1.15, 1.75, track_dist)) * rut_fade_end

    # =========================================================================
    # SCULPT PHYSICALLY MOTIVATED MICRO-TOPOGRAPHY ONTO DEM
    # =========================================================================
    # 1. Multi-octave Highland peat hummocks & tussock hollows (±8 cm organic micro-relief)
    n_macro = fbm_2d(NY, NX, 9.0, 14.0, octaves=4, seed=101)
    n_hummock = fbm_2d(NY, NX, 26.0, 40.0, octaves=3, seed=207)
    n_micro = fbm_2d(NY, NX, 64.0, 96.0, octaves=2, seed=313)
    hummock_dz = ((n_macro - 0.5) * 0.14 + (n_hummock - 0.5) * 0.09 + (n_micro - 0.5) * 0.035)
    # Suppress hummocks on cottage pad & inside tire ruts
    hummock_weight = (1.0 - cottage_mask) * (1.0 - 0.85 * twin_ruts) * (0.35 + 0.65 * (1.0 - yard_mask))
    Z_sculpt = Z + hummock_dz * hummock_weight

    # 2. Carve twin tire ruts (-8 cm) & slight crowned center berm (+2.5 cm)
    rut_noise = 0.75 + 0.50 * n_hummock
    Z_sculpt += (-0.082 * twin_ruts * rut_noise + 0.028 * center_berm) * (1.0 - cottage_mask)

    # 3. Tree root collar mounds around left Sitka trunks & FG-right sapling
    root_mound = np.zeros_like(Z_sculpt)
    for tr in trunks_w:
        tx, ty = tr["base_w"][0], tr["base_w"][1]
        r0 = max(tr["radius_base_m"] * 3.4, 0.85)
        d2 = (X - tx) ** 2 + (Y - ty) ** 2
        mound = np.exp(-0.5 * d2 / (r0 * r0)) * (0.11 + 0.04 * n_hummock)
        root_mound = np.maximum(root_mound, mound)
    sx, sy = float(sapling_w["base_w"][0]), float(sapling_w["base_w"][1])
    root_mound = np.maximum(root_mound, np.exp(-0.5 * ((X - sx) ** 2 + (Y - sy) ** 2) / (0.75 ** 2)) * 0.07)
    Z_sculpt += root_mound * (1.0 - cottage_mask)

    # 4. Lock cottage pad flat + gently level the small gravel turnaround apron beside the door!
    pad_level = np.clip(cottage_mask + turn_apron * 0.72, 0.0, 1.0)
    Z_sculpt = Z_sculpt * (1.0 - pad_level) + pad_z * pad_level
    z_relaxed = blur_f32(Z_sculpt, radius=4.0)
    seam_w = np.clip((1.0 - known) * 0.72, 0.0, 0.72) * (1.0 - cottage_mask) * (1.0 - twin_ruts)
    Z_sculpt = Z_sculpt * (1.0 - seam_w) + z_relaxed * seam_w
    Z_sculpt = 0.85 * Z_sculpt + 0.15 * blur_f32(Z_sculpt, radius=1.2)

    # Compute metric terrain gradients, slope, and Laplacian concavity (for flow/puddle pooling!)
    dx_m = ext_x / (NX - 1)
    dy_m = ext_y / (NY - 1)
    dZ_dy, dZ_dx = np.gradient(Z_sculpt, dy_m, dx_m)
    slope_tan = np.hypot(dZ_dx, dZ_dy)
    slope_deg = np.degrees(np.arctan(slope_tan))

    # Surface normals
    nx_t = -dZ_dx
    ny_t = -dZ_dy
    nz_t = np.ones_like(Z_sculpt)
    nlen = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t) + 1e-8
    nx_t /= nlen
    ny_t /= nlen
    nz_t /= nlen

    # Concavity (positive in hollows/ruts, negative on raised mossy hummocks!)
    z_smooth = blur_f32(Z_sculpt, radius=4.5)
    concavity = np.clip((z_smooth - Z_sculpt) * 7.5, -1.0, 1.0)

    # =========================================================================
    # BUILD 512x512 SPLAT + WETNESS/PUDDLE/CANOPY-AO MAPS
    # =========================================================================
    # Compute at mesh res (NY, NX) then resize smoothly to 512x512
    # Ecological ground pattern matching plate.jpg:
    #   L0 = Scottish spruce-needle duff & humus (dominant under left conifers & shaded banks)
    #   L1 = Warm russet dead-bracken litter (iconic Highland copper carpet on FG bank & track banks)
    #   L2 = Wet Highland cushion moss (raised hummocks, tree root collars, yard verges, central berm)
    #   L3 = Wet peat mud & slate-gravel (track ruts, steep bank scars, cottage threshold)
    n_biome1 = fbm_2d(NY, NX, 5.0, 8.0, octaves=4, seed=411)
    n_biome2 = fbm_2d(NY, NX, 11.0, 17.0, octaves=3, seed=523)

    # Distance to nearest left conifer trunk (needle drop & shade zone!)
    trunk_prox = np.zeros_like(Z_sculpt)
    for tr in trunks_w:
        tx, ty = tr["base_w"][0], tr["base_w"][1]
        d = np.hypot(X - tx, Y - ty)
        trunk_prox = np.maximum(trunk_prox, np.exp(-0.5 * (d / 3.8) ** 2))
    left_forest_zone = np.clip(1.0 - smoothstep(-5.5, 1.5, X), 0.0, 1.0) * (1.0 - smoothstep(14.0, 26.0, Y))

    # Layer weights before normalization (L3_track strictly on track corridor & cottage yard — NEVER on hillside seams!)
    w_track = np.clip(
        twin_ruts * 1.55
        + track_corridor * (0.72 + 0.30 * n_biome2) * (1.0 - 0.62 * center_berm)
        + yard_mask * 0.45 * smoothstep(0.35, 0.72, n_biome2),
        0.0, 1.65,
    )

    # Raised hummocks (-concavity > 0), tree root collars, track center berm, and damp FG central mound -> Moss!
    fg_moss_mound = np.exp(-0.5 * (((X - 0.4) / 2.8) ** 2 + ((Y - 6.8) / 2.6) ** 2))
    w_moss = np.clip(
        0.24
        + 0.68 * smoothstep(0.02, 0.09, root_mound)
        + 0.62 * fg_moss_mound
        + 0.48 * center_berm
        + 0.40 * smoothstep(-0.05, 0.42, -concavity) * (0.4 + 0.6 * n_biome2)
        + 0.32 * yard_mask * (0.5 + 0.5 * n_biome1),
        0.0, 1.3,
    ) * (1.0 - 0.90 * twin_ruts)

    # Open banks (left bank beside track + FG copper-russet slopes + right woodland hillside behind workshop) -> Russet Dead Bracken!
    left_bracken_bank = np.exp(-0.5 * (((X + 11.5) / 6.5) ** 2 + ((Y - 12.5) / 5.5) ** 2))
    fg_bracken_bank = (1.0 - smoothstep(10.5, 19.5, Y)) * (0.45 + 0.55 * n_biome1)
    opp_wood_zone = smoothstep(-3.5, 2.5, s_val)
    # Rich copper-russet dead-bracken woodland slope climbing between & behind the right silver birches (matches ref_right_hillside.png!)
    opp_right_bank = smoothstep(5.5, 11.5, X) * smoothstep(-6.0, 0.5, s_val) * (1.0 - smoothstep(14.0, 26.0, s_val))
    w_russet = np.clip(
        0.22
        + 0.95 * left_bracken_bank
        + 0.68 * fg_bracken_bank * smoothstep(0.30, 0.72, n_biome1)
        + 1.25 * opp_right_bank * (0.48 + 0.52 * n_biome1)
        + 0.45 * smoothstep(0.45, 0.78, n_biome1),
        0.0, 1.65,
    ) * (1.0 - 0.88 * track_corridor) * (1.0 - 0.55 * yard_mask)

    # Spruce-needle duff fills conifer understory (both foreground left trunks AND opposite wooded hillside!), hollows, and transitions!
    w_duff = np.clip(
        0.34
        + 0.75 * trunk_prox
        + 0.52 * left_forest_zone
        + 0.95 * opp_wood_zone * (0.65 + 0.35 * n_biome2)
        + 0.35 * smoothstep(0.0, 0.45, concavity),
        0.0, 1.6,
    ) * (1.0 - 0.82 * twin_ruts)

    w_sum = w_duff + w_russet + w_moss + w_track + 1e-6
    w_duff /= w_sum
    w_russet /= w_sum
    w_moss /= w_sum
    w_track /= w_sum

    # Natural organic rainwater pools strictly in the foreground track ruts & muddy yard hollows
    # (NEVER a mirror-bright water streak on the wooded hillside behind the workshop!)
    puddle_noise = fbm_2d(NY, NX, 9.0, 14.0, octaves=4, seed=619)
    puddle_micro = fbm_2d(NY, NX, 24.0, 36.0, octaves=3, seed=733)
    rut_wobble = twin_ruts * (0.28 + 1.05 * puddle_noise + 0.25 * (puddle_micro - 0.5))
    rut_puddles = smoothstep(0.46, 0.84, rut_wobble) * (1.0 - smoothstep(16.0, 30.0, slope_deg))
    hollow_puddles = smoothstep(0.52, 0.84, concavity * (0.65 + 0.55 * puddle_noise)) * smoothstep(0.30, 0.70, track_corridor + yard_mask * 0.45)
    puddle_mask = np.clip(np.maximum(rut_puddles, hollow_puddles * 0.65) * (1.0 - cottage_mask) * (1.0 - opp_wood_zone), 0.0, 1.0)

    # General rain wetness (whole Scottish forest is damp 0.45..0.95; ruts & hollows saturated 1.0!)
    wetness = np.clip(
        0.48
        + 0.35 * np.clip(concavity, 0.0, 1.0)
        + 0.42 * track_corridor
        + 0.50 * puddle_mask
        + 0.22 * opp_wood_zone
        + 0.16 * (n_biome2 - 0.5),
        0.35, 1.0,
    )

    # Canopy & architectural contact AO baked into terrain (foreground trunks + cottage + FULL opposite wooded hillside!)
    canopy_ao = np.ones_like(Z_sculpt)
    for tr in trunks_w:
        tx, ty = tr["base_w"][0], tr["base_w"][1]
        d = np.hypot(X - tx, Y - ty)
        # Tight dark trunk contact ring + broader soft conifer canopy shade
        canopy_ao *= (1.0 - 0.55 * np.exp(-0.5 * (d / max(tr["radius_base_m"] * 2.2, 0.55)) ** 2))
        canopy_ao *= (1.0 - 0.32 * np.exp(-0.5 * (d / 3.4) ** 2))
    # Sapling crown shade
    d_sap = np.hypot(X - sx, Y - sy)
    canopy_ao *= (1.0 - 0.48 * np.exp(-0.5 * (d_sap / 1.15) ** 2))
    # Cottage wall contact shadow & left woodland shade
    cot_edge = blur_f32((in_main | in_ws).astype(np.float32), radius=9.0)
    canopy_ao *= (1.0 - 0.45 * cot_edge)
    canopy_ao *= (1.0 - 0.22 * left_forest_zone)
    # Dense opposite-ridge Sitka spruce & silver birch forest understory shadow (matches the dark conifer canopy standing on top
    # while preserving warm copper-russet bracken & mossy ground readability on the steep right birch slope!)
    opp_right_shade = smoothstep(1.0, 8.5, X) * smoothstep(-6.0, 1.0, s_val)
    canopy_ao *= (1.0 - 0.52 * opp_wood_zone * (0.76 + 0.24 * n_biome1))
    canopy_ao *= (1.0 - 0.26 * opp_right_shade * (0.72 + 0.28 * n_biome2))
    opp_json = OUT_DIR / "forest_assets" / "opposite_forest_instances.json"
    if opp_json.exists():
        opp_data = json.loads(opp_json.read_text())
        for inst in opp_data.get("sitka", []):
            tx, ty = float(inst["pos"][0]), float(inst["pos"][1])
            d = np.hypot(X - tx, Y - ty)
            canopy_ao *= (1.0 - 0.42 * np.exp(-0.5 * (d / 3.2) ** 2))
    canopy_ao *= np.clip(1.0 - 0.28 * np.clip(concavity, 0.0, 1.0), 0.65, 1.0)
    canopy_ao = np.clip(canopy_ao, 0.16, 1.0)

    # Save 512x512 control maps (note: row 0 = oy min Y, matching UV.y = (y - oy)/ext_y!)
    # CRITICAL: Resize each channel independently as mode="L" so Pillow NEVER premultiplies RGB by Alpha!
    # Also pack splat as (R=russet, G=moss, B=track, A=1.0) so A=255 everywhere and duff = 1 - R - G - B!
    def save_rgba_512(path: Path, r: np.ndarray, g: np.ndarray, b: np.ndarray, a: np.ndarray):
        chans = []
        for c in (r, g, b, a):
            im_c = Image.fromarray(np.round(np.clip(c, 0, 1) * 255).astype(np.uint8), mode="L")
            chans.append(np.asarray(im_c.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8))
        rgba = np.stack(chans, axis=-1)
        Image.fromarray(rgba, mode="RGBA").save(path, optimize=True)

    save_rgba_512(OUT_DIR / "splat_rgba.png", w_russet, w_moss, w_track, np.ones_like(w_track))
    save_rgba_512(OUT_DIR / "wet_ao_rgba.png", wetness, puddle_mask, canopy_ao, np.ones_like(wetness))

    # =========================================================================
    # PACK COMPACT GPU TERRAIN MESH (terrain_pack.bin)
    # Vertex layout (32 bytes = 8 float32): pos(x,y,z), nrm(nx,ny,nz), uv(u,v)
    # =========================================================================
    U_grid, V_grid = np.meshgrid(np.linspace(0.0, 1.0, NX, dtype=np.float32), np.linspace(0.0, 1.0, NY, dtype=np.float32))
    verts = np.stack([X, Y, Z_sculpt, nx_t, ny_t, nz_t, U_grid, V_grid], axis=-1).astype(np.float32)

    # Build CCW upward-facing triangle indices
    jj, ii = np.meshgrid(np.arange(NY - 1, dtype=np.uint32), np.arange(NX - 1, dtype=np.uint32), indexing="ij")
    v00 = jj * NX + ii
    v10 = v00 + 1
    v01 = v00 + NX
    v11 = v01 + 1
    tri1 = np.stack([v00, v10, v11], axis=-1)
    tri2 = np.stack([v00, v11, v01], axis=-1)
    indices = np.concatenate([tri1.reshape(-1, 3), tri2.reshape(-1, 3)], axis=0).astype(np.uint32)

    n_verts = int(NX * NY)
    n_tris = int(len(indices))
    with open(OUT_DIR / "terrain_pack.bin", "wb") as f:
        f.write(struct.pack("<4s4I4f", b"TER1", NX, NY, n_verts, n_tris, ox, oy, ext_x, ext_y))
        f.write(verts.tobytes())
        f.write(indices.tobytes())
    print(f"  Mesh terrain_pack.bin: {NX}x{NY} ({n_verts:,} verts, {n_tris:,} tris, { (OUT_DIR / 'terrain_pack.bin').stat().st_size / 1e6:.2f} MB)")

    # =========================================================================
    # ECOLOGICAL POISSON-DISK BIOME SCATTER PLAN (grounded to exact Z_sculpt!)
    # =========================================================================
    def sample_field(field: np.ndarray, x: float, y: float) -> float:
        fx = np.clip((x - ox) / ext_x * (NX - 1), 0, NX - 1.001)
        fy = np.clip((y - oy) / ext_y * (NY - 1), 0, NY - 1.001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        return float(
            field[iy, ix] * (1 - tx) * (1 - ty)
            + field[iy, ix + 1] * tx * (1 - ty)
            + field[iy + 1, ix] * (1 - tx) * ty
            + field[iy + 1, ix + 1] * tx * ty
        )

    rng = np.random.default_rng(303)
    scatter = []
    placed_xy = []

    # 1. Fixed hero landmarks from site_spec.json (4 left Sitka trunks + FG-right Sitka sapling!)
    for tr in trunks_w:
        tx, ty = float(tr["base_w"][0]), float(tr["base_w"][1])
        tz = sample_field(Z_sculpt, tx, ty)
        scatter.append({
            "species": "sitka_spruce", "role": "hero_trunk", "name": tr["name"],
            "pos": [round(tx, 3), round(ty, 3), round(tz, 3)],
            "scale": round(float(tr["height_m"]) / 6.0, 3),
            "yaw": round(float(rng.uniform(0, 6.283)), 3),
        })
        placed_xy.append((tx, ty, 0.95))

    sz = sample_field(Z_sculpt, sx, sy)
    scatter.append({
        "species": "sitka_sapling", "role": "hero_sapling", "name": "fg_right_sapling",
        "pos": [round(sx, 3), round(sy, 3), round(sz, 3)],
        "scale": 0.92, "yaw": 0.45,
    })
    placed_xy.append((sx, sy, 1.05))

    # 1B. Tall forested trees strictly on THE OTHER SIDE (s_val > +1.5m) of the valley crease Y_trough(X)!
    #     - Slender Highland Silver Birches cluster on the lower-to-mid opposite right slope (X=11..28, s=2..22m)
    #     - Tall Sitka Spruces rise across the opposite hillside behind them (X=-24..+42, s=4..46m)
    ridge_placed = []
    # Silver birches (white-barked tall slender trunks visible right of cottage in plate.jpg!)
    for _ in range(360):
        if sum(1 for r in ridge_placed if r["species"] == "silver_birch") >= 18:
            break
        bx = float(rng.uniform(10.5, 29.0))
        by = float(rng.uniform(19.0, 42.0))
        if sample_field(s_val, bx, by) < 1.8:
            continue
        if sample_field(cottage_mask, bx, by) > 0.05:
            continue
        if any((bx - q["pos"][0])**2 + (by - q["pos"][1])**2 < 1.9**2 for q in ridge_placed):
            continue
        bz = sample_field(Z_sculpt, bx, by)
        rec = {
            "species": "silver_birch", "role": "ridge_tree",
            "pos": [round(bx, 3), round(by, 3), round(bz, 3)],
            "height_m": round(float(rng.uniform(9.5, 14.5)), 2),
            "radius_m": round(float(rng.uniform(0.09, 0.16)), 3),
            "scale": round(float(rng.uniform(1.2, 1.9)), 3),
            "yaw": round(float(rng.uniform(0, 6.283)), 3),
        }
        ridge_placed.append(rec)
        scatter.append(rec)

    # Tall Sitka spruces across the opposite wooded hillside (s_val > 3.5m) matching plate.jpg's skyline!
    for _ in range(1200):
        if sum(1 for r in ridge_placed if r["species"] == "sitka_spruce") >= 52:
            break
        tx = float(rng.uniform(-24.0, 42.0))
        ty = float(rng.uniform(22.0, 68.0))
        if sample_field(s_val, tx, ty) < 3.5:
            continue
        if sample_field(cottage_mask, tx, ty) > 0.05 or sample_field(track_corridor, tx, ty) > 0.10:
            continue
        if any((tx - q["pos"][0])**2 + (ty - q["pos"][1])**2 < 2.9**2 for q in ridge_placed):
            continue
        tz = sample_field(Z_sculpt, tx, ty)
        h_tree = float(rng.uniform(11.0, 17.5))
        rec = {
            "species": "sitka_spruce", "role": "ridge_tree",
            "pos": [round(tx, 3), round(ty, 3), round(tz, 3)],
            "height_m": round(h_tree, 2),
            "radius_m": round(float(rng.uniform(0.18, 0.34)), 3),
            "scale": round(h_tree / 6.0, 3),
            "yaw": round(float(rng.uniform(0, 6.283)), 3),
        }
        ridge_placed.append(rec)
        scatter.append(rec)
    # 1B-ii. Lower opposite-hillside young Quixel Baltic Pine saplings tucked beneath the silver birches
    #        behind the workshop roof (eliminates barren dark slope in right mid-background with ZERO extra draw calls!)
    sap_placed = 0
    for _ in range(420):
        if sap_placed >= 26:
            break
        tx = float(rng.uniform(7.5, 36.0))
        ty = float(rng.uniform(21.5, 45.0))
        if sample_field(s_val, tx, ty) < 1.2:
            continue
        if sample_field(cottage_mask, tx, ty) > 0.05 or sample_field(track_corridor, tx, ty) > 0.10:
            continue
        if any((tx - q["pos"][0])**2 + (ty - q["pos"][1])**2 < 2.1**2 for q in ridge_placed):
            continue
        tz = sample_field(Z_sculpt, tx, ty)
        h_sap = float(rng.uniform(2.8, 5.8))
        rec = {
            "species": "sitka_spruce", "role": "ridge_understory_sapling",
            "pos": [round(tx, 3), round(ty, 3), round(tz - 0.15, 3)],
            "height_m": round(h_sap, 2),
            "radius_m": round(float(rng.uniform(0.08, 0.14)), 3),
            "scale": round(h_sap / 6.0, 3),
            "yaw": round(float(rng.uniform(0, 6.283)), 3),
        }
        ridge_placed.append(rec)
        scatter.append(rec)
        sap_placed += 1
    print(f"  Opposite-slope forest trees: {len(ridge_placed)} tall spruces, silver birches & {sap_placed} lower-slope pine saplings!")
    # 1C. Hero close-foreground lush green Highland ferns + rich ground-cover weaving across the front bank
    HERO_FG_FERNS = [
        ("fern_proc_mound_beech",    -0.92, 2.95, 0.96, 1.85),
        ("fern_proc_vase_lady",       1.38, 3.45, 0.94, 0.55),
        ("fern_proc_juvenile_beech",  0.35, 3.85, 0.92, 3.60),
        # Rich living ground-cover right in the prime front mossy-duff pocket (shamrocks, creeping ivy,
        # native Scottish dwarf birch, cowberry, blaeberry & fine short grass — ZERO barren CGI dirt!)
        ("clover_varieties_highland", -1.95, 3.35, 0.72, 0.85),
        ("clover_varieties_highland", -2.55, 4.05, 0.68, 2.40),
        ("clover_varieties_highland", -1.25, 4.45, 0.74, 4.20),
        ("clover_varieties_highland", -0.35, 3.20, 0.70, 1.35),
        ("english_ivy_highland",      -1.75, 4.15, 0.98, 1.15),
        ("english_ivy_highland",      -2.70, 3.55, 0.92, 3.70),
        ("english_ivy_highland",      -0.85, 4.85, 0.95, 5.10),
        ("dwarf_birch_highland",      -2.30, 4.55, 0.78, 0.90),
        ("dwarf_birch_highland",      -0.65, 5.20, 0.74, 2.85),
        ("lingonberry_highland",      -1.40, 3.85, 0.85, 1.60),
        ("bog_bilberry_highland",     -2.20, 3.75, 0.88, 4.45),
        ("grass_clumps_highland",     -1.65, 3.45, 0.76, 2.10),
        ("tundra_grass_highland",     -2.45, 4.35, 0.78, 0.45),
        # Focal natural micro-cluster right in the foreground mossy shamrock pocket (bilberry + baby fern + ochre moor-grass!)
        ("bilberry_highland",         -2.04, 3.96, 0.92, 1.25),
        ("fern_proc_juvenile_beech",  -1.80, 4.04, 0.90, 2.65),
        ("tundra_grass_highland",     -2.20, 3.86, 0.96, 0.75),
        # Quixel-style root-collar botanical skirts hugging hero Sitka Trunks #3, #4 & #5 (creeping ivy, baby ferns & wood-sorrel!)
        ("english_ivy_highland",      -2.35, 5.45, 1.05, 0.90),
        ("clover_varieties_highland", -2.95, 5.40, 0.78, 2.15),
        ("fern_proc_juvenile_beech",  -2.22, 5.85, 0.88, 0.40),
        ("english_ivy_highland",      -2.45, 7.80, 1.02, 3.30),
        ("fern_proc_juvenile_beech",  -3.15, 7.95, 0.92, 4.10),
        ("english_ivy_highland",      -5.35, 7.35, 1.08, 1.75),
        ("fern_proc_juvenile_beech",  -6.15, 7.40, 0.95, 2.80),
        ("grass_clumps_highland",     -1.52, 11.55, 0.88, 1.15),
        # Greener Highland woodland fern cluster beside utility pole & foreground trunks (replaces overly dry brown patch!)
        ("fern_proc_mound_beech",     -4.65, 10.60, 1.08, 1.40),
        ("fern_proc_vase_lady",       -3.95, 11.45, 1.04, 3.85),
        ("fern_proc_mound_beech",     -5.40, 11.85, 1.06, 5.10),
        ("fern_proc_juvenile_beech",  -4.20, 12.60, 0.96, 2.20),
        ("fern_proc_vase_lady",       -5.85,  9.90, 1.02, 0.70),
        ("fern_proc_mound_beech",     -3.35, 10.25, 0.98, 4.40),
        # Graceful real 3D Cosserat ferns & creeping ivy along the freshly cleaned cottage lower-left stone gable footing!
        ("fern_proc_mound_beech",     -0.65, 14.35, 0.92, 0.85),
        ("fern_proc_juvenile_beech",   0.18, 13.75, 0.84, 2.30),
        ("fern_proc_vase_lady",        1.05, 13.35, 0.90, 4.10),
        ("fern_proc_juvenile_beech",  -0.95, 15.80, 0.82, 5.20),
        ("english_ivy_highland",      -0.45, 14.90, 0.98, 1.50),
        ("english_ivy_highland",       0.60, 13.55, 0.95, 3.40),
        # Tucked-in 3D Highland wall-hugging foundation cluster on the raised stone plinth along the corrugated wall!
        ("fern_proc_mound_beech",       8.22, 14.62, 0.86, 2.35, -4.91),
        ("fern_proc_vase_lady",         8.62, 14.82, 0.84, 1.85, -4.92),
        ("english_ivy_highland",        8.96, 15.03, 0.95, 1.15, -4.84),
        ("blackberry_bramble_highland", 9.26, 15.13, 0.88, 3.40, -4.81),
        ("fern_proc_juvenile_beech",    9.58, 15.26, 0.78, 4.70, -4.77),
    ]
    for item in HERO_FG_FERNS:
        sp_fg, fx_fg, fy_fg, sc_fg, yaw_fg = item[:5]
        fz_fg = item[5] if len(item) > 5 else sample_field(Z_sculpt, fx_fg, fy_fg)
        n_fg = [sample_field(nx_t, fx_fg, fy_fg), sample_field(ny_t, fx_fg, fy_fg), sample_field(nz_t, fx_fg, fy_fg)]
        scatter.append({
            "species": sp_fg, "role": "understory",
            "pos": [round(fx_fg, 3), round(fy_fg, 3), round(fz_fg, 3)],
            "nrm": [round(v, 3) for v in n_fg],
            "scale": sc_fg, "yaw": yaw_fg,
        })
        if "fern" in sp_fg:
            placed_xy.append((fx_fg, fy_fg, 0.72))

    #    Respects: cottage exclusion, track rut exclusion, slope limits, and biome affinity!
    SPECIES_RULES = [
        # (species, count_target, min_spacing_m, scale_range)
        # Balanced Highland ferns (open natural breathing room so moss, shamrocks & grasses shine!)
        ("fern_proc_vase_lady",        16, 0.90, (0.78, 1.12)),
        ("fern_proc_mound_beech",      20, 0.84, (0.80, 1.16)),
        ("fern_proc_juvenile_beech",   18, 0.55, (0.75, 1.15)),
        ("fern_proc_windswept_common", 14, 0.88, (0.78, 1.14)),
        ("fern_proc_giant_lady",        6, 1.45, (0.82, 1.08)),
        ("fern_proc_autumn_amber",     16, 0.82, (0.78, 1.15)),
        ("common_fern_highland",       12, 0.85, (0.78, 1.15)),
        ("bracken_fern_highland",      76, 0.66, (0.85, 1.32)),
        # Lush low living carpet: abundant wood-sorrel shamrocks, creeping Highland ivy & finer short grasses!
        ("clover_varieties_highland", 130, 0.28, (0.58, 0.88)),
        ("english_ivy_highland",       64, 0.40, (0.78, 1.18)),
        ("grass_clumps_highland",     138, 0.28, (0.56, 0.90)),
        ("tundra_grass_highland",     136, 0.28, (0.60, 0.96)),
        ("wild_grass_highland",        92, 0.30, (0.54, 0.88)),
        # Authentic Highland woodland floor shrubs: native dwarf birch, evergreen cowberry, blaeberry & bramble
        ("dwarf_birch_highland",       22, 0.62, (0.62, 0.96)),
        ("lingonberry_highland",       58, 0.36, (0.68, 1.04)),
        ("bog_bilberry_highland",      52, 0.36, (0.68, 1.04)),
        ("bilberry_highland",          30, 0.46, (0.66, 0.98)),
        ("blackberry_bramble_highland",14, 0.85, (0.72, 1.04)),
    ]

    # Exact firewood-rick footprint exclusion right against the workshop front wall
    # (prevents ferns & shrubs from stabbing through the neatly stacked Quixel firewood logs!)
    ws_fl_xy = np.array([fl_base[0] + cot["ws_start_u_m"] * u_ax[0] + cot["ws_protrude_m"] * v_ax[0],
                         fl_base[1] + cot["ws_start_u_m"] * u_ax[1] + cot["ws_protrude_m"] * v_ax[1]], dtype=np.float64)
    ws_fr_xy = np.array([fl_base[0] + cot["ws_end_u_m"] * u_ax[0] + cot["ws_protrude_m"] * v_ax[0],
                         fl_base[1] + cot["ws_end_u_m"] * u_ax[1] + cot["ws_protrude_m"] * v_ax[1]], dtype=np.float64)
    ws_u = ws_fr_xy - ws_fl_xy
    ws_u /= max(float(np.linalg.norm(ws_u)), 1e-6)
    ws_n = np.array([ws_u[1], -ws_u[0]], dtype=np.float64)
    if ws_n[1] > 0.0:
        ws_n = -ws_n

    def in_firewood_pad(x: float, y: float, pad_out: float = 1.08) -> bool:
        dx, dy = x - ws_fl_xy[0], y - ws_fl_xy[1]
        s_w = dx * ws_u[0] + dy * ws_u[1]
        d_w = dx * ws_n[0] + dy * ws_n[1]
        return (0.55 <= s_w <= 4.35) and (-0.25 <= d_w <= pad_out)

    # 1D. Midground Red-Circled Band: lush live 3D bracken hillside across the muddy track (y=12..25m),
    #     grassy meadow around the utility pole, foundation-hugging ferns, AND the mossy knoll &
    #     lower birch-slope understory behind the workshop right roof (x=9..26m, y=16..35m)!
    MID_BAND_RULES = [
        # (species, count, x_range, y_range, scale_range, min_sp)
        ("bracken_fern_highland", 48, (-16.5,  1.2), (12.0, 25.5), (0.95, 1.42), 0.68),
        ("tundra_grass_highland", 42, ( -8.5,  2.2), (12.0, 23.5), (0.72, 1.12), 0.42),
        ("grass_clumps_highland", 32, ( -7.5,  2.4), (11.5, 22.5), (0.68, 1.05), 0.40),
        ("fern_proc_mound_beech", 14, ( -0.8, 12.2), (13.0, 19.5), (0.85, 1.22), 0.72),
        ("fern_proc_vase_lady",    8, ( -0.5, 11.8), (13.2, 18.8), (0.82, 1.15), 0.85),
        # Meticulously dressed steep right Highland hillside climbing from beside the workshop eave
        # right up between & behind the white silver birch trunks (matching ref_right_hillside.png:
        # rich copper-russet bracken carpets, amber autumn ferns, lush green woodland ferns, bilberry & dwarf birch!)
        # Strictly x >= 10.45 so ZERO plants touch the workshop wall or roof!
        ("bracken_fern_highland",  62, ( 10.5, 34.0), (17.5, 38.5), (1.05, 1.72), 0.85),
        ("fern_proc_autumn_amber", 28, ( 10.6, 32.0), (18.0, 36.5), (1.00, 1.55), 0.92),
        ("fern_proc_mound_beech",  28, ( 10.6, 28.5), (17.5, 34.0), (0.95, 1.48), 0.90),
        ("fern_proc_vase_lady",    16, ( 10.8, 26.0), (17.5, 32.5), (0.92, 1.42), 0.98),
        ("bilberry_highland",      26, ( 10.5, 31.0), (17.5, 36.0), (0.95, 1.50), 0.82),
        ("bog_bilberry_highland",  22, ( 11.0, 32.5), (19.0, 37.0), (0.95, 1.52), 0.86),
        ("dwarf_birch_highland",   18, ( 11.5, 33.0), (20.0, 37.5), (1.05, 1.65), 1.05),
        ("tundra_grass_highland",  26, ( 10.5, 25.0), (17.2, 31.0), (0.85, 1.35), 0.65),
    ]
    for sp_m, cnt_m, (xm0, xm1), (ym0, ym1), (sm0, sm1), msp in MID_BAND_RULES:
        got = 0
        for _ in range(cnt_m * 30):
            if got >= cnt_m:
                break
            x = float(rng.uniform(xm0, xm1))
            y = float(rng.uniform(ym0, ym1))
            if sample_field(cottage_mask, x, y) > 0.12 or sample_field(turn_apron, x, y) > 0.25:
                continue
            if in_firewood_pad(x, y, pad_out=1.08 if "fern" in sp_m else 0.72):
                continue
            if sample_field(twin_ruts, x, y) > 0.10 or sample_field(puddle_mask, x, y) > 0.08:
                continue
            # Strictly keep tall ferns OUT of the muddy Land Rover road track corridor!
            if "fern" in sp_m and (sample_field(track_corridor, x, y) > 0.14 or sample_field(track_dist, x, y) < 1.65):
                continue
            # Keep the pole-side pocket lush woodland green instead of dry orange-brown bracken!
            if sp_m == "bracken_fern_highland" and (-6.8 < x < -2.2 and 8.5 < y < 14.2):
                continue
            if any((x - px) ** 2 + (y - py) ** 2 < (msp * 0.85) ** 2 for px, py, _ in placed_xy):
                continue
            z = sample_field(Z_sculpt, x, y)
            n_vec = [sample_field(nx_t, x, y), sample_field(ny_t, x, y), sample_field(nz_t, x, y)]
            scatter.append({
                "species": sp_m, "role": "understory",
                "pos": [round(x, 3), round(y, 3), round(z, 3)],
                "nrm": [round(v, 3) for v in n_vec],
                "scale": round(float(rng.uniform(sm0, sm1)), 3),
                "yaw": round(float(rng.uniform(0, 6.283)), 3),
            })
            placed_xy.append((x, y, msp))
            got += 1

    for sp_name, target_n, min_sp, (s_min, s_max) in SPECIES_RULES:
        added = 0
        is_low_fg = sp_name in (
            "clover_varieties_highland", "english_ivy_highland", "dwarf_birch_highland",
            "grass_clumps_highland", "tundra_grass_highland", "wild_grass_highland",
            "lingonberry_highland", "bog_bilberry_highland", "bilberry_highland",
        )
        for _ in range(target_n * 24):
            if added >= target_n:
                break
            # Bias low ground-cover & shrubs more strongly into the camera-visible foreground (y=2..13m)
            # so the forest floor reads rich, dense & lush rather than sparse/barren!
            y_pow = 1.65 if is_low_fg else 1.25
            y_span = 18.5 if is_low_fg else 23.0
            y = float(oy + 0.5 + (rng.uniform(0, 1) ** y_pow) * y_span)
            x = float(rng.uniform(-14.5 if is_low_fg else -16.5, 11.5 if is_low_fg else 13.0))
            if abs(x) > y * 1.15 + 3.0:
                continue
            # Keep the immediate camera-front edge lush green; russet bracken starts mid-foreground (y >= 6.8m)
            if sp_name == "bracken_fern_highland" and y < 6.8:
                continue
            if sp_name == "fern_proc_autumn_amber" and y < 5.2:
                continue
            if sample_field(cottage_mask, x, y) > 0.08 or sample_field(turn_apron, x, y) > 0.22:
                continue
            if in_firewood_pad(x, y, pad_out=1.08 if not is_low_fg else 0.70):
                continue
            if sample_field(twin_ruts, x, y) > 0.15 or sample_field(puddle_mask, x, y) > 0.10:
                continue
            # Strictly keep all ferns & woody shrubs OUT of the muddy Land Rover track!
            if ("fern" in sp_name or "bramble" in sp_name or "birch" in sp_name) and (
                sample_field(track_corridor, x, y) > 0.14 or sample_field(track_dist, x, y) < 1.65
            ):
                continue
            # Keep the red-circled fern patch beside the utility pole & foreground trunks lush green (not brown bracken!)
            if sp_name in ("bracken_fern_highland", "fern_proc_autumn_amber") and (-6.8 < x < -2.2 and 8.5 < y < 14.2):
                continue
            if sample_field(slope_deg, x, y) > 36.0:
                continue

            wd = sample_field(w_duff, x, y)
            wr = sample_field(w_russet, x, y)
            wm = sample_field(w_moss, x, y)
            wt = sample_field(w_track, x, y)
            wy = sample_field(yard_mask, x, y)

            # Biome affinity probability!
            if sp_name == "clover_varieties_highland":
                # Lush Scottish wood-sorrel thriving across mossy cushions & shaded duff pockets
                prob = np.clip(0.36 + 0.85 * wm + 0.48 * wd - 0.90 * wt, 0.0, 1.0)
            elif sp_name == "english_ivy_highland":
                # Creeping Highland ivy weaving along mossy banks, shaded duff & trunk roots
                prob = np.clip(0.32 + 0.85 * wm + 0.65 * wd - 0.90 * wt, 0.0, 1.0)
            elif sp_name in ("fern_proc_vase_lady", "fern_proc_mound_beech", "fern_proc_juvenile_beech",
                             "fern_proc_giant_lady", "beech_fern_highland", "lady_fern_highland"):
                prob = np.clip(0.16 + 0.95 * wm + 0.65 * wd - 0.85 * wt, 0.0, 1.0)
            elif sp_name in ("bracken_fern_highland", "fern_proc_autumn_amber", "fern_proc_windswept_common", "common_fern_highland"):
                prob = np.clip(0.10 + 1.15 * wr + 0.35 * wd - 0.88 * wt - 0.45 * wy, 0.0, 1.0)
            elif sp_name in ("tundra_grass_highland", "grass_clumps_highland", "wild_grass_highland"):
                prob = np.clip(0.28 + 0.75 * wy + 0.65 * wm + 0.45 * wd + 0.40 * sample_field(center_berm, x, y) - 0.72 * wt, 0.0, 1.0)
            else:
                prob = np.clip(0.26 + 0.82 * wd + 0.65 * wm + 0.42 * wr - 0.88 * wt, 0.0, 1.0)

            if rng.uniform(0, 1) > prob:
                continue

            # Poisson spacing check
            ok = True
            for px, py, pr in placed_xy:
                rr = max(min_sp, pr * 0.55)
                if (x - px) ** 2 + (y - py) ** 2 < rr * rr:
                    ok = False
                    break
            if not ok:
                continue

            z = sample_field(Z_sculpt, x, y)
            n_vec = [sample_field(nx_t, x, y), sample_field(ny_t, x, y), sample_field(nz_t, x, y)]
            scatter.append({
                "species": sp_name, "role": "understory",
                "pos": [round(x, 3), round(y, 3), round(z, 3)],
                "nrm": [round(v, 3) for v in n_vec],
                "scale": round(float(rng.uniform(s_min, s_max)), 3),
                "yaw": round(float(rng.uniform(0, 6.283)), 3),
            })
            placed_xy.append((x, y, min_sp))
            added += 1

    print(f"  Biome scatter: {len(scatter)} grounded instances placed across clearing!")

    # =========================================================================
    # BUILD 4 FULL-PBR GROUND LAYERS
    # =========================================================================
    build_pbr_layers()

    # =========================================================================
    # SAVE METADATA + DIAGNOSTIC TOP-DOWN BLUEPRINT
    # =========================================================================
    # Compute cottage footprint corners in world XY for live 3D overlay
    c_corners = []
    for uu, vv in [(0.0, 0.0), (cot["ridge_len_m"], 0.0), (cot["ridge_len_m"], -2 * cot["half_span_m"]), (0.0, -2 * cot["half_span_m"])]:
        cx = float(fl_base[0] + uu * u_ax[0] + vv * v_ax[0])
        cy = float(fl_base[1] + uu * u_ax[1] + vv * v_ax[1])
        c_corners.append([round(cx, 3), round(cy, 3), round(pad_z, 3)])
    ws_corners = []
    for uu, vv in [(cot["ws_start_u_m"], 0.0), (cot["ws_end_u_m"], 0.0), (cot["ws_end_u_m"], cot["ws_protrude_m"]), (cot["ws_start_u_m"], cot["ws_protrude_m"])]:
        cx = float(fl_base[0] + uu * u_ax[0] + vv * v_ax[0])
        cy = float(fl_base[1] + uu * u_ax[1] + vv * v_ax[1])
        ws_corners.append([round(cx, 3), round(cy, 3), round(pad_z, 3)])

    meta = {
        "grid": {"nx": NX, "ny": NY, "origin_xy": [ox, oy], "extent_xy": [ext_x, ext_y], "z_min": float(Z_sculpt.min()), "z_max": float(Z_sculpt.max())},
        "camera": spec["camera"],
        "cottage": {
            "pad_z": pad_z,
            "ridge_h_m": float(cot["ridge_h_m"]),
            "eave_h_m": float(cot["eave_h_m"]),
            "ws_eave_h_m": float(cot["ws_eave_h_m"]),
            "main_corners_w": c_corners,
            "workshop_corners_w": ws_corners,
            "ridge_p0_w": cot["ridge_p0_w"],
            "ridge_p1_w": cot["ridge_p1_w"],
        },
        "trunks_w": trunks_w,
        "pole_w": pole_w,
        "sapling_w": sapling_w,
        "track_spline_w": [[round(float(p[0]), 3), round(float(p[1]), 3), round(sample_field(Z_sculpt, float(p[0]), float(p[1])), 3)] for p in track_full],
        "n_scatter": len(scatter),
    }
    (OUT_DIR / "terrain_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (OUT_DIR / "biome_scatter.json").write_text(json.dumps(scatter, indent=1) + "\n")

    # Render crisp diagnostic top-down blueprint (splat + puddles + elevation contours + landmarks + scatter!)
    bp = np.zeros((NY, NX, 3), dtype=np.float32)
    # Color code layers cleanly: Duff=dark olive-brown, Russet=copper-rust, Moss=rich green, Track=slate-grey
    bp += w_duff[:, :, None] * np.array([0.26, 0.24, 0.16])
    bp += w_russet[:, :, None] * np.array([0.52, 0.25, 0.16])
    bp += w_moss[:, :, None] * np.array([0.24, 0.44, 0.18])
    bp += w_track[:, :, None] * np.array([0.36, 0.36, 0.40])
    # Standing rainwater puddles in bright cyan-sky!
    bp = bp * (1.0 - puddle_mask[:, :, None] * 0.78) + np.array([0.48, 0.76, 0.92]) * (puddle_mask[:, :, None] * 0.78)
    # Keep blueprint bright across the full clearing frustum (subtle dim only on far back hillside > 28m)
    in_clearing = (1.0 - smoothstep(26.0, 42.0, Y)) * (1.0 - smoothstep(1.05, 1.45, np.abs(X) / np.maximum(Y + 2.0, 1.0)))
    bp *= (0.48 + 0.52 * in_clearing[:, :, None])
    contour = np.abs(np.sin(Z_sculpt * math.pi / 0.5)) < 0.045
    bp[contour] = bp[contour] * 0.45 + 0.22
    # Flip Y so north (+Y forward from camera) is UP in the blueprint!
    bp_W, bp_H = 820, 868
    bp_img = Image.fromarray(np.round(np.clip(bp[::-1], 0, 1) * 255).astype(np.uint8)).resize((bp_W, bp_H), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(bp_img)

    def w2px(x: float, y: float) -> tuple[int, int]:
        u = (x - ox) / ext_x
        v = 1.0 - (y - oy) / ext_y
        return int(u * bp_W), int(v * bp_H)

    # Draw cottage & workshop outlines
    draw.polygon([w2px(p[0], p[1]) for p in c_corners], outline=(255, 110, 90), fill=(90, 45, 40))
    draw.polygon([w2px(p[0], p[1]) for p in ws_corners], outline=(255, 170, 90), fill=(85, 65, 45))
    # Draw scatter dots color-coded by biome species
    sp_col = {
        "beech_fern_highland": (95, 225, 120),
        "lady_fern_highland": (135, 240, 110),
        "bracken_fern_highland": (235, 125, 65),
        "grass_clumps_highland": (210, 220, 105),
        "wild_grass_highland": (185, 200, 95),
        "bilberry_highland": (175, 115, 220),
        "sitka_sapling": (60, 255, 210),
        "sitka_spruce": (255, 235, 95),
        "silver_birch": (235, 245, 255),
    }
    for inst in scatter:
        px, py = w2px(inst["pos"][0], inst["pos"][1])
        r = 6 if inst["role"] == "hero_trunk" or inst["role"] == "hero_sapling" else (5 if inst["role"] == "ridge_tree" else 3)
        col = sp_col.get(inst["species"], (255, 255, 255))
        draw.ellipse((px - r, py - r, px + r, py + r), fill=col, outline=(20, 20, 20))
    # Draw valley trough slope-reversal crease line across blueprint!
    trough_pts = [w2px(float(x_v), float(np.interp(x_v, tx_knots, ty_knots))) for x_v in np.linspace(ox + 1.0, ox + ext_x - 1.0, 40)]
    draw.line(trough_pts, fill=(130, 215, 255), width=3)
    # Camera frustum lines
    c0 = w2px(0.0, 0.0)
    cL = w2px(-32.0, 32.0)
    cR = w2px(46.0, 46.0)
    draw.line([c0, cL], fill=(255, 255, 255), width=2)
    draw.line([c0, cR], fill=(255, 255, 255), width=2)
    bp_img.save(OUT_DIR / "blueprint_topdown.png")
    print("Done! Saved blueprint_topdown.png & all terrain assets to", OUT_DIR)


if __name__ == "__main__":
    main()
