"""G-buffer stage: build a unified 4K+ macro+micro normal and roughness map for dynamic relighting.

Writes bundle/gbuffer.png (RGBA8, linear data):
  RGB = camera-space surface normal encoded in OpenGL convention:
        R = nx * 0.5 + 0.5  (+X right)
        G = ny * 0.5 + 0.5  (+Y up)
        B = (-nz) * 0.5 + 0.5  (+Z toward camera; renderer camera space has +Z forward)
  A   = perceptual roughness in [0.04, 1.0], with 0 reserved for sky / invalid pixels.

Scales across the whole scene:
  1. Macro normals from MoGe-2 (read/moge_raw.npz), depth-gated smoothed.
  2. Plate-derived multi-scale micro-relief across walls, shutters, drainpipes, and snowy ruts.
  3. Fitted 3D objects (bundle.json["objects"], e.g. utility pole): exact analytical macro shape
     plus high-frequency micro-normal + spatially varying roughness:
       --mode plate (Option A, zero-gen): plate photometric height + subtle cylindrical weathered grain.
       --mode regen (Option B, masked 4K regen): aligns a 4K regional pole regeneration, locks macro
         lighting to the plate, fuses MoGe-2 crop normals (when torch/moge available) + 4K photometric
         height gradients for micro-normals, and optionally writes a masked high-frequency albedo base.

usage:
  gbuffer.py <scene_dir> [--mode plate|regen] [--regen 0] [--width 4128] [--out bundle/gbuffer.png] [--base-out ...]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, cv2


def srgb_to_lin(im):
    s = im.astype(np.float32) / 255.0
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(l):
    l = np.clip(l, 0.0, 1.0)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1.0 / 2.4) - 0.055)


def norm3(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def tangent_basis(N):
    """Orthonormal (T, B) tangent basis for camera-space normals N (+x right, +y up, +z forward).
    T points roughly +X (image +u), B points roughly +Y (image -v)."""
    up = np.zeros_like(N)
    up[..., 1] = 1.0
    alt = np.zeros_like(N)
    alt[..., 2] = -1.0
    use_alt = np.abs(N[..., 1]) > 0.95
    ref = np.where(use_alt[..., None], alt, up)
    # For N=(0,0,-1) and ref=(0,1,0): cross(ref, N) = (-1,0,0), so cross(N, ref) = (+1,0,0) = +X!
    T = norm3(np.cross(N, ref))
    # Ensure T aligns with +X where possible
    flip = T[..., 0] < 0
    T = np.where(flip[..., None], -T, T)
    # For N=(0,0,-1) and T=(1,0,0): cross(T, N) = (0,1,0) = +Y!
    B = norm3(np.cross(T, N))
    return T, B


def rnm_blend(n_base, n_detail_ts):
    """Reoriented Normal Mapping (RNM, Barré-Brisebois & Hill / hypbr standard):
    rotates tangent-space micro-normal n_detail_ts (x right, y up, z outward > 0) onto camera-space n_base."""
    T, B = tangent_basis(n_base)
    # Build tangent-space perturbation and compose via exact RNM quaternion rotation around +Z -> n_base:
    # Since n_base is already in camera space with orthonormal (T, B, n_base), mapping tangent-space
    # unit vector n_detail_ts = (dx, dy, dz) directly into the (T, B, n_base) frame IS the exact geodesic
    # rotation of (0,0,1) -> n_base applied to n_detail_ts!
    return norm3(n_detail_ts[..., 0:1] * T + n_detail_ts[..., 1:2] * B + n_detail_ts[..., 2:3] * n_base)


def perturb_normal(N, dh_du, dh_dv, strength=1.0):
    """Perturb camera-space normal N by image-space height slopes (dh/du right, dh/dv down) using RNM."""
    # Ridge peak at u=0: left slope has dh_du > 0 and faces -T; above peak has dh_dv > 0 and faces +B.
    nx = -dh_du * strength
    ny = dh_dv * strength
    nz = np.ones_like(nx, dtype=np.float32)
    n_ts = norm3(np.stack([nx, ny, nz], axis=-1))
    return rnm_blend(N, n_ts)


def toksvig_specular_aa(N, rough, strength=0.45):
    """Kaplanyan / Toksvig specular anti-aliasing (as in hypbr): fold local 3x3 normal variance into
    effective perceptual roughness so high-frequency 4K micro-normals never sparkle or alias."""
    n_avg = np.stack([cv2.GaussianBlur(N[..., c], (0, 0), 0.85) for c in range(3)], axis=-1)
    len_avg = np.clip(np.linalg.norm(n_avg, axis=-1), 0.0, 1.0)
    var_n = np.maximum(1.0 - len_avg * len_avg, 0.0)
    alpha = np.clip(rough, 0.04, 1.0) ** 2
    alpha_aa = np.sqrt(np.clip(alpha * alpha + strength * var_n, 0.04 ** 4, 1.0))
    return np.clip(np.sqrt(alpha_aa), 0.08, 0.98)


def height_gradients(lum, sigmas=((1.0, 3.5, 0.65), (2.5, 9.0, 0.35)), eps=0.025):
    """Multi-scale normalized band-pass height field and its Scharr slopes (dh/du, dh/dv)."""
    h = np.zeros_like(lum, dtype=np.float32)
    for s_lo, s_hi, w in sigmas:
        lo = cv2.GaussianBlur(lum, (0, 0), s_lo)
        hi = cv2.GaussianBlur(lum, (0, 0), s_hi)
        h += w * (lo - hi) / (hi + eps)
    dh_du = cv2.Scharr(h, cv2.CV_32F, 1, 0) / 32.0
    dh_dv = cv2.Scharr(h, cv2.CV_32F, 0, 1) / 32.0
    return h, dh_du, dh_dv


def procedural_pole_height(theta, y_m, seed=42):
    """Deterministic round weathered-pole relief in cylinder coordinates (theta rad, y_m metres).
    Wraps smoothly around a circular cross-section: fine vertical grain, hairline checks, and natural
    weathered pitting (zero-gen)."""
    rng = np.random.default_rng(seed)

    def value_noise_2d(u, v, pu, pv, s):
        g = rng.standard_normal((pv, pu)).astype(np.float32)
        pad = max(4, int(round(s * 4)))
        gp = np.pad(g, ((pad, pad), (pad, pad)), mode="wrap")
        gp = cv2.GaussianBlur(gp, (0, 0), s)[pad:-pad, pad:-pad]
        gp /= max(float(gp.std()), 1e-5)
        # Pad by 2 for seamless cubic wrap sampling
        gw = np.pad(gp, ((2, 2), (2, 2)), mode="wrap")
        uu = (u % pu).astype(np.float32) + 2.0
        vv = (v % pv).astype(np.float32) + 2.0
        return cv2.remap(gw, uu, vv, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Anisotropic vertical weathered wood/pole grain (circumference ~0.75 m, height ~5.6 m)
    grain_macro = value_noise_2d(theta * 24.0, y_m * 2.2, 128, 64, 0.85)
    grain_fine = value_noise_2d(theta * 72.0, y_m * 9.0, 256, 256, 0.70)
    # Subtle hairline vertical seasoning checks / cracks (narrow recessed lines along the grain)
    checks_raw = value_noise_2d(theta * 42.0, y_m * 3.0, 256, 128, 0.55)
    checks = -np.maximum(np.abs(checks_raw) - 1.35, 0.0) ** 1.3 * 1.4
    # Fine porous surface roughness / micro-pitting (~2-6 mm physical scale)
    micro = value_noise_2d(theta * 64.0, y_m * 58.0, 256, 512, 0.65)
    return 0.34 * grain_macro + 0.36 * grain_fine + 0.38 * checks + 0.24 * micro


def infer_moge_crop_normal(bgr_crop):
    """Run MoGe-2-vitl-normal on a high-res crop when running on the GPU worker; returns None if unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        from moge.model.v2 import MoGeModel
        dev = torch.device("cuda:0")
        model = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").to(dev).eval()
        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
        # MoGe-2 runs cleanly up to ~1536 long side; preserve high detail on the tight pole crop
        h, w = rgb.shape[:2]
        sc = min(1.0, 1600.0 / max(h, w))
        if sc < 1.0:
            rgb_s = cv2.resize(rgb, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = rgb
        x = torch.tensor(rgb_s / 255.0, dtype=torch.float32, device=dev).permute(2, 0, 1)
        with torch.no_grad():
            out = model.infer(x)
        n = out.get("normal")
        if n is None:
            return None
        n = n.float().cpu().numpy() * np.array([1.0, -1.0, 1.0], np.float32)  # camera space (+x, +y up, +z fwd)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        return norm3(n)
    except Exception as e:
        print(f"moge crop normal skipped: {e}", file=sys.stderr)
        return None


def align_regen_pole(orig_crop, regen_full, mask_crop):
    """Align 4K regenerated crop to plate crop via ECC affine and lock macro lighting/color to plate."""
    h, w = orig_crop.shape[:2]
    reg = cv2.resize(regen_full, (w, h), interpolation=cv2.INTER_AREA)
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3.0)
    shift = None
    try:
        # Align on a 2x downsampled copy for speed and stability, then scale translation
        g0, g1 = cv2.resize(g(orig_crop), (w // 2, h // 2)), cv2.resize(g(reg), (w // 2, h // 2))
        warp = np.eye(2, 3, dtype=np.float32)
        _, warp = cv2.findTransformECC(
            g0, g1, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-5), None, 5
        )
        warp[0, 2] *= 2.0
        warp[1, 2] *= 2.0
        reg = cv2.warpAffine(reg, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        shift = [round(float(warp[0, 2]), 2), round(float(warp[1, 2]), 2)]
    except cv2.error as e:
        print(f"ECC align fallback: {e}", file=sys.stderr)

    # Lock macro lighting/color to original plate (in linear RGB)
    o_lin = srgb_to_lin(orig_crop[..., ::-1])
    r_lin = srgb_to_lin(reg[..., ::-1])
    # Low-pass sigma ~ 1/28 of crop width (~52 plate px) locks macro shading/tone completely to plate
    sig = max(12.0, w / 28.0)
    o_low = cv2.GaussianBlur(o_lin, (0, 0), sig)
    r_low = cv2.GaussianBlur(r_lin, (0, 0), sig)
    matched = r_lin * np.clip(o_low / np.maximum(r_low, 1e-4), 0.55, 1.8)
    matched_bgr = (lin_to_srgb(matched)[..., ::-1] * 255.0 + 0.5).astype(np.uint8)
    return matched_bgr, matched, o_lin, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene_dir")
    ap.add_argument("--mode", choices=["plate", "regen"], default="plate")
    ap.add_argument("--regen", default="0", help="Candidate index or path for --mode regen")
    ap.add_argument("--width", type=int, default=4128, help="Output G-buffer width (default 4128 = 3/4 of 5504)")
    ap.add_argument("--out", default="bundle/gbuffer.png")
    ap.add_argument("--base-out", default=None, help="Optional output path for albedo-enhanced base (regen mode)")
    ap.add_argument("--vis-out", default="proxy/gbuffer_vis.png")
    ap.add_argument("--nb3-normals", default=None, help="Optional Nano Banana 3 camera-space normal PNG for Macro-Anchored RNM fusion")
    args = ap.parse_args()

    sd = Path(args.scene_dir)
    B = json.loads((sd / "bundle/bundle.json").read_text())
    base_bgr = cv2.imread(str(sd / "bundle/base.jpg"))
    plate_bgr = cv2.imread(str(sd / "plate/plate_hi.jpg"))
    if plate_bgr is None:
        plate_bgr = cv2.imread(str(sd / "bundle/plate.jpg"))
    PH, PW = base_bgr.shape[:2]
    GW = args.width
    GH = int(round(GW * PH / PW))
    # Keep even dimensions
    GW, GH = GW // 2 * 2, GH // 2 * 2

    # 1. Load MoGe-2 macro normals and depth
    moge_npz = sd / "read/moge_raw.npz"
    if moge_npz.exists():
        z = np.load(moge_npz)
        N_raw = z["normal"].astype(np.float32) * np.array([1.0, -1.0, 1.0], np.float32)  # camera space (+x, +y up, +z fwd)
        depth_raw = z["depth"].astype(np.float32)
        valid_raw = z["mask"].astype(bool) & np.isfinite(depth_raw) & np.isfinite(N_raw).all(-1)
        K = z["intrinsics"]
        fx, fy, cx_n, cy_n = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    else:
        mn = cv2.imread(str(sd / "read/moge_normal.png")).astype(np.float32)[..., ::-1] / 255.0 * 2.0 - 1.0
        N_raw = np.stack([mn[..., 0], mn[..., 1], -mn[..., 2]], axis=-1)
        valid_raw = cv2.imread(str(sd / "read/moge_mask.png"), 0) > 127
        depth_raw = None
        air = B["air"]
        fx, fy, cx_n, cy_n = air["fx"], air["fy"], 0.5, 0.5

    # Clean & upsample macro normals to (GW, GH)
    N_raw[~valid_raw] = np.array([0.0, 0.0, -1.0], np.float32)
    N_raw = norm3(N_raw)
    # Mild bilateral-like smooth on macro normals to eliminate MoGe high-freq chatter while preserving corners
    N_sm = np.stack([cv2.bilateralFilter(N_raw[..., c], 7, 0.25, 3.0) for c in range(3)], axis=-1)
    N_sm[~valid_raw] = np.array([0.0, 0.0, -1.0], np.float32)
    N_macro = norm3(cv2.resize(N_sm, (GW, GH), interpolation=cv2.INTER_CUBIC))
    valid = cv2.resize(valid_raw.astype(np.float32), (GW, GH), interpolation=cv2.INTER_LINEAR) > 0.5

    # 2. Global plate-derived micro-relief + roughness (prefer overcast dusk albedo if present so pitch-black night
    #    shadows still yield crisp, noise-free stucco/foliage/asphalt micro-normals and roughness!)
    dusk_p = sd / "plate/helpers/albedo_dusk_hi.jpg"
    relief_bgr = cv2.imread(str(dusk_p)) if dusk_p.exists() else base_bgr
    base_g = cv2.resize(relief_bgr, (GW, GH), interpolation=cv2.INTER_AREA)
    base_lin = srgb_to_lin(base_g[..., ::-1])
    lum = base_lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    h_glob, du_glob, dv_glob = height_gradients(lum, sigmas=((1.0, 3.5, 0.65), (2.5, 9.0, 0.35)), eps=0.025)
    # Clamp gradients to avoid extreme spikes at hard albedo contrast edges (windows, cables, signs)
    du_glob = np.clip(du_glob, -1.4, 1.4)
    dv_glob = np.clip(dv_glob, -1.4, 1.4)
    if args.nb3_normals:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
        from nano_banana_3 import decode_nb3_normals, fuse_macro_with_nb3_normals
        nb3_gl, nb3_valid = decode_nb3_normals(Path(args.nb3_normals), target_wh=(GW, GH))
        # Macro normals in gbuffer.py are (+x right, +y up, +z forward); OpenGL camera space is (+x, +y, -z)
        m_gl = np.stack([N_macro[..., 0], N_macro[..., 1], -N_macro[..., 2]], axis=-1)
        n_gl = fuse_macro_with_nb3_normals(
            m_gl, nb3_gl,
            valid_mask=(nb3_valid & valid),
            detail_sigma_px=max(12.0, 24.0 * GW / 4128.0),
            detail_gain=1.0,
            meso_blend=0.25,
            auto_flip_x=True,
            camera_space_z_floor=0.06,
        )
        N = np.stack([n_gl[..., 0], n_gl[..., 1], -n_gl[..., 2]], axis=-1)
    else:
        N = perturb_normal(N_macro, du_glob, dv_glob, strength=0.32)

    # Global roughness: matte plaster/snow (~0.86), damp darker surfaces/lower masonry (~0.66), sky=0
    snow_like = (N_macro[..., 1] > 0.65) & (lum > 0.06)
    rough = np.full((GH, GW), 0.85, np.float32)
    # Darker masonry/wood/trim/metal tends to have tighter specular response when damp
    dark_factor = np.clip((0.06 - lum) / 0.05, 0.0, 1.0)
    rough -= 0.14 * dark_factor
    # Snow ruts: ridges slightly icier (0.76), troughs softer (0.89)
    rough = np.where(snow_like, np.clip(0.84 - 0.14 * np.clip(h_glob, -0.5, 0.5), 0.68, 0.92), rough)
    rough = np.clip(rough - 0.05 * np.clip(h_glob, -0.6, 0.6), 0.30, 0.96)

    # 3. Fitted 3D objects (utility pole, etc.)
    obj_report = []
    for obj in B.get("objects", []):
        if obj.get("kind") != "post":
            continue
        A = np.array(obj["top_m"], np.float32)
        Bp = np.array(obj["foot_m"], np.float32)
        rt, rf = float(obj["radius_top_m"]), float(obj["radius_foot_m"])
        axis_v = Bp - A
        axis_len = float(np.linalg.norm(axis_v))
        ax = axis_v / axis_len

        # Pixel-space bounding box of the post at (GW, GH)
        if "edge_l" in obj and "ref_size" in obj:
            rw, rh = obj["ref_size"]
            sx, sy = GW / rw, GH / rh
            al, bl = obj["edge_l"]
            ar, br = obj["edge_r"]
            yt_g, yf_g = obj["y_range"][0] * sy, obj["y_range"][1] * sy
            x_min = max(0, int(min(al + bl * obj["y_range"][0], al + bl * obj["y_range"][1]) * sx) - 28)
            x_max = min(GW, int(max(ar + br * obj["y_range"][0], ar + br * obj["y_range"][1]) * sx) + 28)
            y_min = max(0, int(yt_g) - 16)
            # Extend ~2.4% past fitted foot_y so the round cylinder reaches cleanly down to the snow contact line
            y_max = min(GH, int(yf_g + 0.032 * (yf_g - yt_g)) + 12)
        else:
            # Project endpoints if edge_l missing
            px_t = (0.5 + fx * A[0] / A[2]) * GW
            py_t = (0.5 - fy * A[1] / A[2]) * GH
            px_f = (0.5 + fx * Bp[0] / Bp[2]) * GW
            py_f = (0.5 - fy * Bp[1] / Bp[2]) * GH
            hw_max = max(rt, rf) / min(A[2], Bp[2]) * fx * GW + 20
            x_min, x_max = max(0, int(min(px_t, px_f) - hw_max)), min(GW, int(max(px_t, px_f) + hw_max))
            y_min, y_max = max(0, int(py_t) - 12), min(GH, int(py_f) + 12)

        yy, xx = np.mgrid[y_min:y_max, x_min:x_max].astype(np.float32)
        u_grid = (xx + 0.5) / GW
        v_grid = (yy + 0.5) / GH
        # Camera rays in camera space (+x right, +y up, +z forward)
        ray = np.stack([(u_grid - cx_n) / fx, -(v_grid - cy_n) / fy, np.ones_like(u_grid)], axis=-1)
        d = norm3(ray)

        # Exact sub-pixel silhouette & view-aligned tapered-cylinder normals from fitted plate edges (objects.py).
        # Using the fitted plate edges directly guarantees 0.0 px registration error against plate_hi.jpg (no 2 px spill
        # onto background snow), and aligning the cylinder tangent frame to the camera view ray ensures dot(N, V) -> 0
        # smoothly at BOTH the left and right silhouettes (exact ray-traced limb falloff).
        if "edge_l" in obj and "ref_size" in obj:
            y_ref = (yy + 0.5) * (rh / GH)
            xl_g = (al + bl * y_ref) * (GW / rw)
            xr_g = (ar + br * y_ref) * (GW / rw)
            xc_g = 0.5 * (xl_g + xr_g)
            hw_g = np.maximum(0.5 * (xr_g - xl_g), 1.0)
            hgt = (y_ref - obj["y_range"][0]) / max(obj["y_range"][1] - obj["y_range"][0], 1.0)
            rho = (xx + 0.5 - xc_g) / hw_g
            # Sub-pixel coverage inset by 0.4 px so outer anti-aliased snow pixels never receive tilted pole normals
            dist_in_px = (1.0 - np.abs(rho)) * hw_g - 0.4
            hgt_end = 1.022
            cov_x = np.clip(dist_in_px + 0.5, 0.0, 1.0)
            cov_y = np.clip((hgt + 0.004) / 0.008, 0.0, 1.0) * np.clip((hgt_end + 0.003 - hgt) / 0.006, 0.0, 1.0)
            cov = np.clip(cov_x * cov_y, 0.0, 1.0)
            # At the very bottom (hgt > 0.995), mask out bright white snow overlapping the pole base
            lum_patch_raw = lum[y_min:y_max, x_min:x_max]
            cov = np.where((hgt > 0.995) & (lum_patch_raw > 0.085), 0.0, cov)
            # View-aligned cylinder basis at each row: c_front faces camera perpendicular to axis, c_right points +X along limb
            q_axis = A + ax * (np.clip(hgt, 0.0, hgt_end) * axis_len)[..., None]
            v_to_cam = norm3(-q_axis)
            c_front = norm3(v_to_cam - ax * (v_to_cam * ax).sum(-1, keepdims=True))
            c_right = norm3(np.cross(c_front, -ax))
            rho_c = np.clip(rho, -0.996, 0.996)
            N_cyl = norm3(rho_c[..., None] * c_right + np.sqrt(np.maximum(1.0 - rho_c * rho_c, 0.0))[..., None] * c_front)
            theta = np.arcsin(rho_c)
            y_m = hgt * axis_len
        else:
            b_dot = (d * ax).sum(-1)
            w0 = -A
            hgt = (float(np.dot(ax, w0)) - b_dot * (d * w0).sum(-1)) / np.maximum(1.0 - b_dot * b_dot, 1e-5) / axis_len
            hgt_end = 1.022
            R = rt + (rf - rt) * np.clip(hgt, 0.0, hgt_end)
            oP = w0 - ax * float(np.dot(w0, ax))
            dP = d - ax * b_dot[..., None]
            dl = np.maximum(np.linalg.norm(dP, axis=-1), 1e-6)
            dn = dP / dl[..., None]
            tm = -(oP * dn).sum(-1)
            miss_vec = oP[None, None, :] + dn * tm[..., None]
            miss = np.linalg.norm(miss_vec, axis=-1)
            q_axis = A + ax * (np.clip(hgt, 0.0, hgt_end) * axis_len)[..., None]
            pxm = q_axis[..., 2] / (fx * GW)
            cov_x = np.clip((R - miss) / np.maximum(pxm, 1e-5) + 0.5, 0.0, 1.0)
            cov_y = np.clip((hgt + 0.004) / 0.008, 0.0, 1.0) * np.clip((hgt_end + 0.003 - hgt) / 0.006, 0.0, 1.0)
            cov = np.clip(cov_x * cov_y, 0.0, 1.0)
            miss_c = np.minimum(miss, R * 0.996)
            tin = (tm - np.sqrt(np.maximum(R * R - miss_c * miss_c, 0.0))) / dl
            N_cyl = norm3(oP[None, None, :] + dP * tin[..., None])
            cam_to_post = norm3(A + 0.5 * axis_v)
            c_right = norm3(np.cross(cam_to_post, -ax))
            c_front = norm3(np.cross(-ax, c_right))
            theta = np.arctan2((N_cyl * c_right).sum(-1), (N_cyl * -c_front).sum(-1))
            y_m = hgt * axis_len

        # Compute pole micro-relief and roughness according to mode
        lum_patch = lum[y_min:y_max, x_min:x_max]
        # Mask interior of pole for clean edge-free filtering (extrapolate interior across edge)
        inside = cov > 0.5
        if inside.sum() < 100:
            continue

        # Inpaint luminance outside pole silhouette with nearest pole pixel so Gaussian blurs don't pull sky/snow across the pole edge!
        lum_clean = lum_patch.copy()
        for row in range(lum_clean.shape[0]):
            xs = np.nonzero(inside[row])[0]
            if len(xs) > 4:
                l_idx, r_idx = xs[0] + 1, xs[-1] - 1
                lum_clean[row, :l_idx] = lum_clean[row, l_idx]
                lum_clean[row, r_idx + 1:] = lum_clean[row, r_idx]

        # Dampness / vertical foot gradient (lower 1.8m of pole is damp/stained near snow)
        foot_damp = np.clip((hgt - 0.62) / 0.35, 0.0, 1.0)
        dark_stain = np.clip((np.median(lum_patch[inside]) - lum_clean) / max(float(np.median(lum_patch[inside])), 0.02), -0.5, 1.0)

        mode_info = {"kind": "post", "mode": args.mode, "box_px": [x_min, y_min, x_max, y_max], "pixels": int(inside.sum())}

        if args.mode == "plate":
            # Option A (zero-gen): photometric height from plate + subtle cylindrical weathered-pole grain
            h_plate, du_p, dv_p = height_gradients(
                lum_clean,
                sigmas=((0.9, 3.0, 0.50), (2.5, 8.5, 0.60), (7.0, 20.0, 0.35)),
                eps=0.015,
            )
            # Procedural fine weathered grain in round cylinder UV space (wraps & foreshortens physically)
            h_proc = procedural_pole_height(theta, y_m, seed=1301)
            du_proc = cv2.Scharr(h_proc, cv2.CV_32F, 1, 0) / 32.0
            dv_proc = cv2.Scharr(h_proc, cv2.CV_32F, 0, 1) / 32.0
            # Combine plate-derived relief + fine cylindrical grain
            du_tot = np.clip(du_p * 1.25 + du_proc * 0.28, -1.8, 1.8)
            dv_tot = np.clip(dv_p * 1.10 + dv_proc * 0.22, -1.8, 1.8)
            # Attenuate micro-perturbation gently at extreme grazing limbs (|theta| > 1.25 rad)
            limb_att = np.clip(np.cos(theta) ** 0.45, 0.2, 1.0)
            N_pole = perturb_normal(N_cyl, du_tot * limb_att, dv_tot * limb_att, strength=0.68)
            # Spatially varying roughness: weathered pole 0.84, damp stained lower foot down to 0.54, checks rougher
            rough_pole = 0.84 - 0.22 * foot_damp - 0.10 * np.clip(dark_stain, 0.0, 1.0) - 0.07 * np.clip(h_proc, -1.0, 1.0)
            rough_pole = np.clip(rough_pole, 0.48, 0.94)
            mode_info["relief_rms"] = round(float(np.hypot(du_tot[inside], dv_tot[inside]).mean()), 4)

        else:
            # Option B (masked 4K regen): align 4K regenerated round pole, lock macro lighting, extract micro-normal + HF albedo
            meta_p = sd / "plate/repair/pole_round.json"
            if not meta_p.exists():
                meta_p = sd / "plate/repair/pole_regen.json"
            meta = json.loads(meta_p.read_text())
            ca, cb, cw, ch = meta["crop"]
            stem = "pole_round" if meta_p.name == "pole_round.json" else "pole_regen"
            rpath = Path(args.regen) if Path(args.regen).exists() else sd / f"plate/repair/{stem}_{args.regen}.png"
            regen_full = cv2.imread(str(rpath))
            orig_crop = plate_bgr[cb:cb + ch, ca:ca + cw]
            matched_bgr, matched_lin, orig_lin, shift = align_regen_pole(orig_crop, regen_full, None)
            mode_info["regen_file"] = rpath.name
            mode_info["ecc_shift_px"] = shift

            # Project matched 4K regen crop onto the G-buffer pole patch
            # Map G-buffer box [x_min:x_max, y_min:y_max] -> plate_hi coordinates -> crop coordinates
            px_x = (xx + 0.5) * (PW / GW) - ca
            px_y = (yy + 0.5) * (PH / GH) - cb
            reg_patch_lin = cv2.remap(matched_lin, px_x, px_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            orig_patch_lin = cv2.remap(orig_lin, px_x, px_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
            reg_lum = reg_patch_lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)

            # Extrapolate across silhouette before filtering
            reg_lum_clean = reg_lum.copy()
            for row in range(reg_lum_clean.shape[0]):
                xs = np.nonzero(inside[row])[0]
                if len(xs) > 4:
                    l_idx, r_idx = xs[0] + 1, xs[-1] - 1
                    reg_lum_clean[row, :l_idx] = reg_lum_clean[row, l_idx]
                    reg_lum_clean[row, r_idx + 1:] = reg_lum_clean[row, r_idx]

            # Photometric multi-scale height gradients from the crisp 4K regen
            h_reg, du_r, dv_r = height_gradients(
                reg_lum_clean,
                sigmas=((0.75, 2.5, 0.65), (2.0, 7.0, 0.65), (6.0, 18.0, 0.40)),
                eps=0.015,
            )

            # Optional MoGe-2 normal estimation on the tight 4K regenerated pole crop (mid-frequency geometric relief)
            # Crop tightly around pole inside matched_bgr for maximum MoGe resolution
            p_x0 = max(0, int(x_min * PW / GW) - ca - 120)
            p_x1 = min(cw, int(x_max * PW / GW) - ca + 120)
            p_y0 = max(0, int(y_min * PH / GH) - cb - 60)
            p_y1 = min(ch, int(y_max * PH / GH) - cb + 60)
            moge_n_crop = infer_moge_crop_normal(matched_bgr[p_y0:p_y1, p_x0:p_x1])
            if moge_n_crop is not None:
                # Extract high-pass tangent residual from MoGe-2 crop normals (above low-freq macro)
                moge_patch = cv2.remap(moge_n_crop, px_x - p_x0, px_y - p_y0, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
                moge_low = norm3(np.stack([cv2.GaussianBlur(moge_patch[..., c], (0, 0), 18.0) for c in range(3)], axis=-1))
                # Project (moge_patch - moge_low) onto local tangent (T, B) of N_cyl
                Tc, Bc = tangent_basis(N_cyl)
                dm = moge_patch - moge_low
                du_moge = -(dm * Tc).sum(-1)
                dv_moge = (dm * Bc).sum(-1)
                du_tot = np.clip(du_r * 1.15 + du_moge * 0.90, -2.0, 2.0)
                dv_tot = np.clip(dv_r * 1.05 + dv_moge * 0.90, -2.0, 2.0)
                mode_info["normal_source"] = "moge2_crop+photometric_4k"
            else:
                du_tot = np.clip(du_r * 1.25, -2.0, 2.0)
                dv_tot = np.clip(dv_r * 1.15, -2.0, 2.0)
                mode_info["normal_source"] = "photometric_4k"

            limb_att = np.clip(np.cos(theta) ** 0.45, 0.2, 1.0)
            N_pole = perturb_normal(N_cyl, du_tot * limb_att, dv_tot * limb_att, strength=0.72)

            # Roughness from regen cavity/height + damp lower-foot stain
            cavity = np.clip(-h_reg, 0.0, 1.0)
            rough_pole = 0.80 - 0.22 * foot_damp - 0.10 * np.clip(dark_stain, 0.0, 1.0) + 0.14 * cavity
            rough_pole = np.clip(rough_pole, 0.46, 0.95)
            mode_info["relief_rms"] = round(float(np.hypot(du_tot[inside], dv_tot[inside]).mean()), 4)

            # Optionally write masked high-frequency albedo base (macro lighting locked to plate!)
            if args.base_out:
                # Compute HF detail ratio at full 5504x3072 plate resolution inside the soft pole mask
                full_base = srgb_to_lin(base_bgr[..., ::-1])
                # Pole mask in crop space
                cov_full = cv2.resize(cov, (int(round((x_max - x_min) * PW / GW)), int(round((y_max - y_min) * PH / GH))), interpolation=cv2.INTER_LINEAR)
                fx0 = int(round(x_min * PW / GW)); fy0 = int(round(y_min * PH / GH))
                fh, fw = cov_full.shape[:2]
                # Softly erode 1.5 px at rim so sky/wall silhouette is untouched
                pole_m = np.zeros((PH, PW), np.float32)
                pole_m[fy0:fy0 + fh, fx0:fx0 + fw] = cov_full
                pole_m = cv2.GaussianBlur(cv2.erode(pole_m, np.ones((3, 3), np.uint8)), (0, 0), 1.0)
                # Extract high-frequency albedo ratio from aligned regen vs original plate crop (macro lighting locked!)
                sig_hf = 18.0  # ~18 plate px (~4 cm on pole) — locks all macro lighting/shading to plate
                lw = np.array([0.2126, 0.7152, 0.0722], np.float32)
                r_y = matched_lin @ lw; o_y = orig_lin @ lw
                r_hf = (r_y + 2e-3) / (cv2.GaussianBlur(r_y, (0, 0), sig_hf) + 2e-3)
                o_hf = (o_y + 2e-3) / (cv2.GaussianBlur(o_y, (0, 0), sig_hf) + 2e-3)
                hf_ratio = np.clip(r_hf / np.maximum(o_hf, 0.25), 0.55, 1.85)
                # Subtle chromatic detail from regen (only high-freq)
                r_col_hf = (matched_lin + 2e-3) / (cv2.GaussianBlur(matched_lin, (0, 0), sig_hf) + 2e-3)
                o_col_hf = (orig_lin + 2e-3) / (cv2.GaussianBlur(orig_lin, (0, 0), sig_hf) + 2e-3)
                col_ratio = np.clip(r_col_hf / np.maximum(o_col_hf, 0.25), 0.65, 1.6)
                # Blend 75% luminance HF + 25% color HF so hue stays locked to dusk plate
                detail_mul = 0.75 * hf_ratio[..., None] + 0.25 * col_ratio
                mc = pole_m[cb:cb + ch, ca:ca + cw, None]
                full_base[cb:cb + ch, ca:ca + cw] = full_base[cb:cb + ch, ca:ca + cw] * (1.0 - mc + mc * detail_mul)
                out_bp = sd / args.base_out
                cv2.imwrite(
                    str(out_bp),
                    (lin_to_srgb(full_base)[..., ::-1] * 255.0 + 0.5).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
                )
                mode_info["base_out"] = args.base_out

        # Clean MoGe-2's blurry normal skirt in a narrow collar outside the pole silhouette so background snow/walls
        # right next to the pole keep their true flat/horizontal normals instead of inheriting tilted pole normals.
        collar = max(12, int(round(16 * GW / 3840.0)))
        bg_N = N[y_min:y_max, x_min:x_max].copy()
        bg_r = rough[y_min:y_max, x_min:x_max].copy()
        for row in range(inside.shape[0]):
            xs = np.nonzero(inside[row])[0]
            if len(xs) > 4:
                l_idx, r_idx = int(xs[0]), int(xs[-1])
                ls = max(0, l_idx - collar - 2)
                if l_idx > 0:
                    bg_N[row, max(0, l_idx - collar):l_idx] = bg_N[row, ls]
                    bg_r[row, max(0, l_idx - collar):l_idx] = bg_r[row, ls]
                rs = min(inside.shape[1] - 1, r_idx + collar + 2)
                if r_idx + 1 < inside.shape[1]:
                    bg_N[row, r_idx + 1:min(inside.shape[1], r_idx + 1 + collar)] = bg_N[row, rs]
                    bg_r[row, r_idx + 1:min(inside.shape[1], r_idx + 1 + collar)] = bg_r[row, rs]

        # Composite pole G-buffer cleanly into scene G-buffer
        c3 = cov[..., None]
        N[y_min:y_max, x_min:x_max] = norm3(bg_N * (1.0 - c3) + N_pole * c3)
        rough[y_min:y_max, x_min:x_max] = bg_r * (1.0 - cov) + rough_pole * cov
        valid[y_min:y_max, x_min:x_max] |= (cov > 0.05)
        obj_report.append(mode_info)

    # Apply Toksvig / Kaplanyan specular anti-aliasing across the entire 4K G-buffer (prevents sub-pixel sparkling)
    N = norm3(N)
    rough = np.where(valid, toksvig_specular_aa(N, rough, strength=0.45), 0.0)
    # Encode RGBA8: OpenGL normal convention (R=nx, G=ny, B=-nz) and A=roughness (0 on sky)
    N_enc = np.stack([N[..., 0] * 0.5 + 0.5, N[..., 1] * 0.5 + 0.5, (-N[..., 2]) * 0.5 + 0.5], axis=-1)
    N_enc[~valid] = np.array([0.5, 0.5, 1.0], np.float32)
    A_enc = np.where(valid, np.clip(rough, 0.04, 1.0), 0.0)
    rgba = np.dstack([N_enc, A_enc])
    bgra8 = np.clip(rgba * 255.0 + 0.5, 0, 255).astype(np.uint8)[..., [2, 1, 0, 3]]

    out_path = sd / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), bgra8, [cv2.IMWRITE_PNG_COMPRESSION, 6])

    # Update bundle.json only when writing the default bundle/gbuffer.png
    if args.out == "bundle/gbuffer.png":
        B["gbuffer"] = {"file": "gbuffer.png", "size": [GW, GH], "mode": args.mode, "objects": obj_report}
        (sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1))

    # Save visual inspection sheet (Normal RGB + Roughness, full + pole 1:1 crop)
    if args.vis_out:
        vis_p = sd / args.vis_out
        vis_p.parent.mkdir(parents=True, exist_ok=True)
        n_bgr = bgra8[..., :3]
        r_bgr = cv2.cvtColor(bgra8[..., 3], cv2.COLOR_GRAY2BGR)
        top_row = np.hstack([cv2.resize(n_bgr, (960, 540), interpolation=cv2.INTER_AREA),
                             cv2.resize(r_bgr, (960, 540), interpolation=cv2.INTER_AREA)])
        if obj_report:
            x0, y0, x1, y1 = obj_report[0]["box_px"]
            cx = (x0 + x1) // 2
            cy1 = min(GH, y1 + 20); cy0 = max(0, cy1 - 640)
            cx0 = max(0, cx - 160); cx1 = min(GW, cx + 160)
            p_base = base_g[cy0:cy1, cx0:cx1]
            p_n = n_bgr[cy0:cy1, cx0:cx1]
            p_r = r_bgr[cy0:cy1, cx0:cx1]
            # Pad/scale bottom row to 1920 wide
            bot = np.hstack([p_base, p_n, p_r])
            bot = cv2.resize(bot, (1920, int(round(bot.shape[0] * 1920 / bot.shape[1]))), interpolation=cv2.INTER_NEAREST)
            vis = np.vstack([top_row, bot])
        else:
            vis = top_row
        cv2.imwrite(str(vis_p), vis, [cv2.IMWRITE_PNG_COMPRESSION, 6])

    print("RESULT", json.dumps({"out": args.out, "size": [GW, GH], "mode": args.mode, "objects": obj_report}))


if __name__ == "__main__":
    main()
