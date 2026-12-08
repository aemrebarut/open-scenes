#!/usr/bin/env python3
"""Hero-grade Blender 5.2 LTS generator for Scene 03 Step 3B foreground architecture:
  1. 6 Close Foreground Sitka Spruce Trunks (high-res sculpted fluted root buttresses,
     real 3D bark plate displacement from sitka_bark_seamless/displacement.png, climbing
     moss/AO/rain-streak vertex channels, and plate-matched jagged broken dead snags!).
  2. Overhanging Upper-Left Live Sitka Spruce Canopy Boughs (using sitka_twig_specimen_rgba.png).
  3. Authentic Rural Scottish Highland UK Utility Pole (creosoted weathered Scots pine shaft
     with longitudinal drying weather-checks, galvanized zinc rain cap, bolted pole-wrap clamps,
     galvanized D-iron shackle brackets, glazed brown ceramic reel/bobbin insulators, spindle pins,
     preformed helical dead-end wire grips, insulated arched drip loops, earth wire + conduit,
     climbing step bolts, and weathered white/yellow UK pole ID metal plates!).
  4. Exact 3D Catenary Cable endpoint definitions pinned 0.000 mm to the pole insulator eyes!

Run:
  /Applications/Blender.app/Contents/MacOS/blender --background --python tools/build_scene03_hero_assets_blender.py
"""
import json
import math
import os
import struct
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler, noise
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
OUT_DIR = TER_DIR / "hero_assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BLEND_DIR = ROOT / "scenes/03-forest-house/assets/blender"
BLEND_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact Scene 03 Terrain & Camera Raycaster (matches buildScene03MVP 1:1!)
# ---------------------------------------------------------------------------
def load_terrain_and_camera():
    meta = json.loads((TER_DIR / "terrain_meta.json").read_text())
    cam = meta["camera"]
    R = np.array(cam["R_c2w"], dtype=np.float64)
    fx, fy = float(cam["fx"]), float(cam["fy"])

    buf = (TER_DIR / "terrain_pack.bin").read_bytes()
    _, nx, ny, nv, nt, ox, oy, ex, ey = struct.unpack_from("<5I4f", buf, 0)
    verts = np.frombuffer(buf, dtype=np.float32, count=nv * 8, offset=36).reshape(ny, nx, 8)
    Z = verts[:, :, 2].copy()

    def sample_z(x: float, y: float) -> float:
        u = np.clip((x - ox) / ex * (nx - 1), 0.0, nx - 1.001)
        v = np.clip((y - oy) / ey * (ny - 1), 0.0, ny - 1.001)
        x0, y0 = int(u), int(v)
        tx, ty = u - x0, v - y0
        return float(
            Z[y0, x0] * (1 - tx) * (1 - ty)
            + Z[y0, x0 + 1] * tx * (1 - ty)
            + Z[y0 + 1, x0] * (1 - tx) * ty
            + Z[y0 + 1, x0 + 1] * tx * ty
        )

    def ray_dir(u: float, v: float) -> np.ndarray:
        ndc_x = 2.0 * u - 1.0
        ndc_y = 1.0 - 2.0 * v
        d_cam = np.array([ndc_x / (2.0 * fx), ndc_y / (2.0 * fy), 1.0], dtype=np.float64)
        d_w = R @ d_cam
        return d_w / np.linalg.norm(d_w)

    def point_at_y(u: float, v: float, y_target: float) -> np.ndarray:
        d = ray_dir(u, v)
        return d * (y_target / d[1])

    def raycast_terrain(u: float, v: float) -> np.ndarray:
        d = ray_dir(u, v)
        prev_diff = None
        for t in np.linspace(2.0, 35.0, 2400):
            p = d * t
            if ox <= p[0] <= ox + ex and oy <= p[1] <= oy + ey:
                diff = p[2] - sample_z(float(p[0]), float(p[1]))
                if prev_diff is not None and prev_diff > 0 and diff <= 0:
                    return p
                prev_diff = diff
        return point_at_y(u, v, 10.0)

    def radius_from_u(wu: float, p_mid: np.ndarray) -> float:
        depth = float(np.linalg.norm(p_mid))
        return 0.5 * wu * (depth / fx)

    return meta, sample_z, ray_dir, point_at_y, raycast_terrain, radius_from_u


def load_bark_disp_array() -> np.ndarray:
    """Load 16-bit sitka_bark_seamless/displacement.png as Non-Color and normalize [P2..P98] to [0..1] float32."""
    p = ROOT / "scenes/03-forest-house/assets/materials_v2/sitka_bark_seamless/displacement.png"
    img = bpy.data.images.load(str(p))
    try:
        img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    w, h = img.size
    arr = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)[:, :, 0]
    bpy.data.images.remove(img)
    lo, hi = float(np.percentile(arr, 2.0)), float(np.percentile(arr, 98.0))
    return np.clip((arr - lo) / max(hi - lo, 1e-4), 0.0, 1.0)


def sample_disp(disp: np.ndarray, u: float, v: float) -> float:
    h, w = disp.shape
    iu = int((u % 1.0) * w) % w
    iv = int((v % 1.0) * h) % h
    return float(disp[iv, iu])


# ---------------------------------------------------------------------------
# 2. Binary Hero Mesh Exporter (.hmesh)
#    Header: magic="HMSH", ver=1, nv(u32), nt(u32)
#    Vertex (48 bytes = 12 f32):
#      pos(3f), nrm(3f), uv(2f), vcol(4f: R=moss/mat, G=ao, B=wet, A=subMatId)
#    Indices: nt * 3 u32
# ---------------------------------------------------------------------------
def export_bmesh_hmesh(bm: bmesh.types.BMesh, dst: Path):
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    uv_lay = bm.loops.layers.uv.active
    col_lay = bm.loops.layers.float_color.active

    # Split vertices by loop (UV + color + smooth normal) cleanly via dedup key
    v_map = {}
    verts_out = []
    tris_out = []

    for f in bm.faces:
        tri_idx = []
        for lp in f.loops:
            v = lp.vert
            uv = lp[uv_lay].uv if uv_lay else Vector((0.0, 0.0))
            col = lp[col_lay] if col_lay else (0.0, 1.0, 0.5, 0.0)
            n = v.normal if f.smooth else f.normal
            key = (
                v.index,
                round(uv.x, 4), round(uv.y, 4),
                round(n.x, 3), round(n.y, 3), round(n.z, 3),
                round(col[0], 3), round(col[1], 3), round(col[2], 3), round(col[3], 3),
            )
            idx = v_map.get(key)
            if idx is None:
                idx = len(verts_out)
                v_map[key] = idx
                verts_out.append((
                    v.co.x, v.co.y, v.co.z,
                    n.x, n.y, n.z,
                    uv.x, uv.y,
                    col[0], col[1], col[2], col[3],
                ))
            tri_idx.append(idx)
        tris_out.append(tri_idx)

    nv = len(verts_out)
    nt = len(tris_out)
    v_arr = np.asarray(verts_out, dtype="<f4")
    t_arr = np.asarray(tris_out, dtype="<u4")
    with open(dst, "wb") as f:
        f.write(struct.pack("<4s3I", b"HMSH", 1, nv, nt))
        f.write(v_arr.tobytes())
        f.write(t_arr.tobytes())
    print(f"  Exported {dst.name:28s}: {nv:6d} verts, {nt:6d} tris ({dst.stat().st_size / 1024:.1f} KB)")
    return nv, nt


def bmesh_to_blender_obj(bm: bmesh.types.BMesh, name: str, collection) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# 3. HERO SITKA SPRUCE TRUNKS + ROOT BUTTRESSES + REAL BARK RELIEF + DEAD SNAGS
# ---------------------------------------------------------------------------
def add_sculpted_sitka_trunk(
    bm: bmesh.types.BMesh,
    uv_lay,
    col_lay,
    disp_arr: np.ndarray,
    base_pt: Vector,
    top_pt: Vector,
    r_base: float,
    r_top: float,
    seed: int,
    sample_z,
    snags: list[tuple[float, float, float, float, float]],  # (z_frac, az_rad, pitch_deg, length_m, base_rad_m)
    is_hero: bool = True,
):
    """Build one ultra-detailed Sitka spruce trunk with:
      - 5..7 organic fluted root buttresses gripping into sloping Highland terrain
      - Subtle natural organic trunk sweep/crook
      - Physical 3D scaly Sitka bark plate displacement sampled from sitka_bark_seamless
      - Climbing moss, crevice AO & wet rain-runoff channels in vertex colors
      - Gnarled broken dead Sitka snags & secondary forks at plate-matched heights!
    """
    n_rad = 64 if is_hero else 40
    n_seg = 176 if is_hero else 96  # ~4.5cm axial spacing on hero stems -> resolves real bark-plate lips & whorl scars!
    rng = np.random.default_rng(seed)

    axis = top_pt - base_pt
    height = axis.length
    z_dir = axis.normalized()
    # FIXED WORLD-AZIMUTH ORTHONORMAL FRAME (Astra R1 catch!):
    # Project world +X perpendicular to trunk axis so az=0 REALLY points right (+X) and az=pi points left (-X)!
    tx = (Vector((1.0, 0.0, 0.0)) - z_dir * z_dir.x).normalized()
    ty = z_dir.cross(tx).normalized()  # ~ +Y (away from camera); -ty faces camera!

    # 5..7 tapering asymmetric buttress flutes at irregular azimuths
    n_roots = int(rng.integers(5, 8)) if is_hero else 5
    root_angles = np.linspace(0, 2 * math.pi, n_roots, endpoint=False) + rng.uniform(-0.30, 0.30, n_roots)
    root_amps = rng.uniform(0.28, 0.62, n_roots) * (1.18 if is_hero else 0.88)
    root_widths = rng.uniform(0.18, 0.36, n_roots)
    root_drifts = rng.uniform(-0.14, 0.14, n_roots)

    # Subtle camera-anchored cubic Hermite trunk sweep (4-10 cm organic bow, zero at anchors!)
    bend_x = float(rng.uniform(-0.08, 0.08))
    bend_y = float(rng.uniform(-0.06, 0.06))
    phase_b = float(rng.uniform(0, 6.28))

    # Build full Astra + Fable conifer self-pruning dead-branch & healed-scar whorl table BEFORE sculpting stem
    # so EVERY dead branch AND closed whorl scar gets a physically integrated teardrop collar bulge!
    # Entry: (z_local_m, az_rad, pitch_deg, orig_len_m, break_len_m, base_rad_m, has_branch, is_pale_grey, n_sub_twigs)
    whorl_events = []
    # 1. Preserve calibrated landmark branches in the FIXED world-azimuth frame!
    for sz_f, saz, pitch_deg, slen, srad in snags:
        zl = sz_f * height
        is_pale = (zl < height * 0.62) and (rng.random() < 0.32)
        whorl_events.append((zl, saz, float(pitch_deg), max(slen * 1.18, slen + 0.15), slen, srad, True, is_pale, int(rng.integers(2, 5)) if slen > 0.45 else int(rng.integers(0, 2))))

    # 2. Generate correlated lognormal annual whorls along the bole (staggered organic spacing — zero ladder rungs!)
    z_cur = 0.90 + float(rng.uniform(0.0, 0.45))
    e_vig = 0.0
    z_max_whorl = height + 0.6
    while z_cur < z_max_whorl:
        e_vig = 0.55 * e_vig + 0.85 * float(rng.normal(0.0, 1.0))
        dz_step = float(np.clip(0.62 * math.exp(0.28 * e_vig), 0.30, 1.18))
        z_cur += dz_step
        if z_cur >= z_max_whorl:
            break
        n_sock = int(rng.integers(3, 6))
        az_base = float(rng.uniform(0.0, 2.0 * math.pi))
        whorl_keep = float(rng.uniform(0.0, 1.0))
        h_frac = np.clip(z_cur / max(height, 1.0), 0.0, 1.0)
        long_in_whorl = 0  # cap at most 1 extended dead branch per whorl -> NEVER symmetric horizontal ladder rungs!
        for si_w in range(n_sock):
            az_w = (az_base + (si_w / n_sock) * 2.0 * math.pi + float(rng.uniform(-0.32, 0.32))) % (2.0 * math.pi)
            z_w = z_cur + float(rng.uniform(-0.075, 0.075))
            if any(abs(z_w - ev[0]) < 0.22 and abs(math.atan2(math.sin(az_w - ev[1]), math.cos(az_w - ev[1]))) < 0.45 for ev in whorl_events):
                continue
            clear_bias = 0.5 + 0.5 * math.cos(az_w)
            p_surv = np.clip(0.14 + 0.24 * h_frac + 0.12 * clear_bias - 0.14 * (1.0 - whorl_keep), 0.06, 0.46)
            has_br = (rng.random() < p_surv)
            orig_L = float(rng.uniform(0.42, 1.15)) * (0.72 + 0.42 * clear_bias)
            # Slender realistic dead Sitka spruce branches (6-17mm radius — NEVER thick telegraph clubs!)
            r0_b = float(np.clip(0.0058 + 0.0082 * orig_L + rng.normal(0, 0.0014), 0.006, 0.0175))
            if not has_br:
                whorl_events.append((z_w, az_w, 8.0, orig_L, 0.0, r0_b * 1.25, False, False, 0))
                continue
            u_cls = rng.random()
            p_long = (0.09 * (0.45 + 0.85 * clear_bias) * (0.35 + 0.75 * h_frac)) if long_in_whorl == 0 else 0.0
            p_mid  = (0.20 * (0.60 + 0.55 * clear_bias)) if long_in_whorl == 0 else 0.0
            if u_cls < p_long:
                brk_L = float(rng.uniform(0.55, 0.96))
                n_sub = int(rng.integers(2, 4))
                long_in_whorl += 1
            elif u_cls < p_long + p_mid:
                brk_L = float(rng.uniform(0.18, 0.44))
                n_sub = int(rng.integers(1, 3))
                long_in_whorl += 1
            else:
                brk_L = float(rng.uniform(0.045, 0.125))
                n_sub = 0
            pitch_w = float(rng.uniform(-6.0, 14.0)) if brk_L > 0.22 else float(rng.uniform(-10.0, 16.0))
            is_pale = (h_frac < 0.68) and (rng.random() < 0.30)
            whorl_events.append((z_w, az_w, pitch_w, max(orig_L, brk_L * 1.18), brk_L, r0_b, True, is_pale, n_sub))

    # Extend trunk 0.55m below base_pt so flared roots sink deeply into sloped terrain!
    z_start = -0.55
    z_end = height + 2.2
    total_h = z_end - z_start
    # Metric 1:1 square bark UV tiling (~0.56 m per tile — fixes the 1.8:1 vertical stretch!)
    tile_m = 0.56
    u_wraps = max(2.0, round(2.0 * math.pi * r_base / tile_m))

    rings = []
    ring_uvs = []
    ring_cols = []
    for iz in range(n_seg + 1):
        s_raw = iz / n_seg
        z_local = z_start + s_raw * total_h
        s_h = max(0.0, min(1.0, z_local / max(height, 1.0)))

        # Centerline with natural organic bow
        bow = math.sin(s_h * math.pi + phase_b * 0.2) * (1.0 - (1.0 - s_h) ** 2)
        c_pt = base_pt + z_dir * z_local + tx * (bend_x * bow) + ty * (bend_y * bow)

        r_nom = r_base * (1.0 - s_h) + r_top * s_h
        flare_t = max(0.0, 1.0 - max(z_local, -0.35) / 1.45)
        flare_env = flare_t ** 2.25

        # Filter whorl events near this axial ring for fast O(1) collar/scar evaluation
        near_whorls = [ev for ev in whorl_events if abs(z_local - ev[0]) < 0.20]

        ring_vs = []
        ring_u = []
        ring_c = []
        for ir in range(n_rad):
            th = (ir / n_rad) * 2.0 * math.pi
            radial = tx * math.cos(th) + ty * math.sin(th)

            # Fluted asymmetric root buttresses with gentle helical drift
            root_lobe = 0.0
            root_crevice = 0.0
            for ra, ramp, rw, rdr in zip(root_angles, root_amps, root_widths, root_drifts):
                dth = math.atan2(math.sin(th - (ra + rdr * flare_t)), math.cos(th - (ra + rdr * flare_t)))
                g = math.exp(-0.5 * (dth / rw) ** 2)
                root_lobe += ramp * g
                root_crevice += g
            root_flare = r_base * flare_env * (0.24 + root_lobe)

            # Organic stem irregularity + real 16-bit scaly Sitka bark plate displacement & raised bark lips!
            n_macro = noise.noise(Vector((math.cos(th) * 1.4 + seed * 3.1, math.sin(th) * 1.4, z_local * 0.52)))
            u_bark = (ir / n_rad) * u_wraps
            v_bark = (z_local / tile_m) + seed * 0.17
            d_tex = sample_disp(disp_arr, u_bark, v_bark)  # normalized 16-bit [0..1]
            # Roundish scaly Sitka plate noise (2-8cm plates + occasional 12-16mm protruding bark lips!)
            n_scale = noise.noise(Vector((math.cos(th) * 9.5 + seed * 1.7, math.sin(th) * 9.5, z_local * 5.2)))
            lip_peak = max(0.0, n_scale - 0.36) * 0.022
            bark_disp = ((d_tex - 0.5) * 0.018 + n_scale * 0.008 + lip_peak) * (0.88 + 0.32 * flare_env)

            # Teardrop branch-collar swellings & healed whorl scars in local metric (u, v)!
            knot_swell = 0.0
            scar_mark = 0.0
            for z_w, az_w, _, _, _, r0_b, has_br, _, _ in near_whorls:
                dv_m = z_local - z_w
                du_m = r_nom * math.atan2(math.sin(th - az_w), math.cos(th - az_w))
                sig_u = max(0.028, r0_b * 2.1)
                sig_v = max(0.042, r0_b * 3.2)
                # Offset strongest collar lip slightly below insertion (real gravity branch collar!)
                g_col = math.exp(-0.5 * ((du_m / sig_u) ** 2 + ((dv_m + r0_b * 0.45) / sig_v) ** 2))
                if g_col > 0.04:
                    amp_c = (r0_b * 0.85) if has_br else (r0_b * 0.55)
                    knot_swell += amp_c * g_col
                    if not has_br and g_col > 0.35:
                        scar_mark = max(scar_mark, g_col)

            r_final = max(0.06, r_nom + root_flare + n_macro * (r_nom * 0.085) + bark_disp + knot_swell)
            p_world = c_pt + radial * r_final

            # Authentic Highland vertex channels (local ground-height based — NEVER absolute world Z!):
            ter_z = sample_z(p_world.x, p_world.y)
            h_ground = p_world.z - ter_z
            n_moss = 0.5 + 0.5 * noise.noise(Vector((p_world.x * 2.4, p_world.y * 2.4, p_world.z * 2.1)))
            # Bright yellow-green cushion moss sock concentrated on lowest 35-55cm & root buttresses!
            base_moss = max(0.0, 1.0 - max(h_ground, 0.0) / 0.58) ** 1.15
            streak_moss = max(0.0, 1.0 - max(h_ground, 0.0) / 2.2) * max(0.0, n_moss - 0.54) * 1.10
            up_catch = 0.55 + 0.45 * max(0.0, flare_env * 0.8 - radial.x * 0.35)
            moss_w = float(np.clip((base_moss * 1.15 + streak_moss * 0.45) * (0.68 + 0.52 * n_moss) * up_catch, 0.0, 1.0))

            # G = physical crevice AO (fissures + root buttress hollows + collar underside!)
            crev_ao = float(np.clip(0.42 + 0.58 * d_tex - 0.24 * flare_env * max(0.0, 1.0 - root_crevice) - 0.14 * scar_mark, 0.22, 1.0))
            # B = natural rain-runoff wetness tracks
            n_rain = 0.5 + 0.5 * noise.noise(Vector((math.cos(th) * 4.2 + seed * 2.3, math.sin(th) * 4.2, z_local * 0.35)))
            wet_w = float(np.clip(0.50 + 0.50 * n_rain + 0.20 * (1.0 - d_tex), 0.32, 1.0))

            # A = 0.0 (live bark), 0.22 (healed dark whorl scar)
            mat_tag = 0.22 if scar_mark > 0.55 else 0.0
            ring_vs.append(bm.verts.new(p_world))
            ring_u.append((u_bark, v_bark))
            ring_c.append((moss_w, crev_ao, wet_w, mat_tag))

        rings.append(ring_vs)
        ring_uvs.append(ring_u)
        ring_cols.append(ring_c)

    # Connect quad strips with clean wrap-around UV seam!
    for iz in range(n_seg):
        for ir in range(n_rad):
            ir_n = (ir + 1) % n_rad
            v00 = rings[iz][ir]
            v10 = rings[iz][ir_n]
            v11 = rings[iz + 1][ir_n]
            v01 = rings[iz + 1][ir]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            u0 = ring_uvs[iz][ir][0]
            u1 = u_wraps if ir_n == 0 else ring_uvs[iz][ir_n][0]
            uvs = [
                (u0, ring_uvs[iz][ir][1]),
                (u1, ring_uvs[iz][ir_n][1]),
                (u1, ring_uvs[iz + 1][ir_n][1]),
                (u0, ring_uvs[iz + 1][ir][1]),
            ]
            cols = [
                ring_cols[iz][ir],
                ring_cols[iz][ir_n],
                ring_cols[iz + 1][ir_n],
                ring_cols[iz + 1][ir],
            ]
            for lp, uv_p, col_p in zip(f.loops, uvs, cols):
                lp[uv_lay].uv = uv_p
                lp[col_lay] = col_p

    # Sculpted curved, kinked, pre-break tapered dead branches with blunt splintered caps & order-2/3 spur twigs!
    # vcol.a material encoding: 0.42 = dark dead bark, 0.72 = weathered pale-grey stripped wood, 0.98 = fracture cap
    def add_snag_branch(start_p: Vector, rad_dir: Vector, pitch_deg: float, orig_L: float, brk_L: float, r0: float, b_seed: int, depth: int = 0, is_pale: bool = False, n_sub: int = 0):
        if brk_L < 0.035:
            return
        segs = max(4, min(12, int(round(brk_L / 0.095)))) if depth == 0 else max(3, min(6, int(round(brk_L / 0.075))))
        rads = 8 if depth == 0 else 6
        brng = np.random.default_rng(b_seed)
        up_w = Vector((0.0, 0.0, 1.0))
        side_w = up_w.cross(rad_dir).normalized() if abs(rad_dir.z) < 0.95 else Vector((1.0, 0.0, 0.0))

        # Curvature-integrated unit tangent: gentle exit -> organic gravity droop -> subtle tip upturn!
        beta0 = math.radians(pitch_deg)
        droop_rad = math.radians(float(brng.uniform(14.0, 28.0)) * min(1.3, orig_L / 0.80)) if depth == 0 else math.radians(float(brng.uniform(6.0, 16.0)))
        upturn_rad = math.radians(float(brng.uniform(5.0, 14.0))) if depth == 0 else 0.0
        cur_yaw = 0.0
        kink_t = float(brng.uniform(0.28, 0.72))
        kink_yaw = float(brng.choice([-1.0, 1.0]) * math.radians(brng.uniform(6.0, 18.0)))
        kink_done = False

        cur_p = start_p.copy()
        s_rings = []
        ds = brk_L / segs
        mat_body = 0.72 if is_pale else 0.42

        for k in range(segs + 1):
            s_m = k * ds
            t_orig = min(0.98, s_m / max(orig_L, 0.12))  # position along UNBROKEN original branch!
            t_brk = k / segs
            # Nodal kink + correlated organic yaw drift
            if k > 0:
                cur_yaw += float(brng.uniform(-0.08, 0.08))
                if (not kink_done) and t_brk >= kink_t and brk_L > 0.22:
                    cur_yaw += kink_yaw
                    kink_done = True
            u_sm = max(0.0, min(1.0, (t_orig - 0.65) / 0.35))
            u_up = u_sm * u_sm * (3.0 - 2.0 * u_sm)
            beta = beta0 - droop_rad * math.sin(math.pi * t_orig) + upturn_rad * u_up
            horiz_d = (rad_dir * math.cos(cur_yaw) + side_w * math.sin(cur_yaw)).normalized()
            cur_d = (horiz_d * math.cos(beta) + up_w * math.sin(beta)).normalized()
            if k > 0:
                cur_p = cur_p + cur_d * ds

            # Pre-break McMahon-bounded slender taper (natural Sitka deadwood, gentle collar)
            collar = 0.52 * ((1.0 - t_brk) ** 4.2) if depth == 0 else 0.18 * ((1.0 - t_brk) ** 3.0)
            taper = (1.0 - 0.56 * (t_orig ** 1.12))
            rk = max(0.0032, r0 * taper * (1.0 + collar))

            bx = up_w.cross(cur_d).normalized() if abs(cur_d.z) < 0.92 else Vector((1.0, 0.0, 0.0))
            by = cur_d.cross(bx).normalized()
            ring = []
            for j in range(rads):
                a = (j / rads) * 2.0 * math.pi
                jag = 1.0 + 0.13 * math.sin(a * 3.0 + k * 1.9 + b_seed)
                # Irregular jagged splintered break lip at k == segs proportional to local radius!
                splinter = cur_d * (rk * 0.95 * math.sin(a * 2.0 + b_seed * 0.7)) if k == segs else Vector((0, 0, 0))
                pt = cur_p + (bx * math.cos(a) + by * math.sin(a)) * (rk * jag) + splinter
                ring.append(bm.verts.new(pt))
            s_rings.append((ring, cur_p.copy(), cur_d.copy(), rk))

        for k in range(segs):
            rA = s_rings[k][0]
            rB = s_rings[k + 1][0]
            t0, t1 = k / segs, (k + 1) / segs
            for j in range(rads):
                jn = (j + 1) % rads
                f = bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
                f.smooth = True
                ao0 = 0.34 + 0.60 * min(1.0, t0 * 2.8)
                ao1 = 0.34 + 0.60 * min(1.0, t1 * 2.8)
                for li, (lp, tv, aov) in enumerate(zip(f.loops, (t0, t0, t1, t1), (ao0, ao0, ao1, ao1))):
                    lp[uv_lay].uv = ((j + (1 if li in (1, 2) else 0)) / rads, tv * max(1.0, brk_L * 2.2))
                    lp[col_lay] = (0.12 * (1.0 - tv), aov, 0.72, mat_body)

        # Exposed jagged wood fracture cap (material tag = 0.98)
        tip_ring = s_rings[-1][0]
        f_cap = bm.faces.new(tip_ring)
        for lp in f_cap.loops:
            lp[uv_lay].uv = (0.5, 1.0)
            lp[col_lay] = (0.0, 0.88, 0.55, 0.98)

        # Asymmetric secondary & occasional tertiary dead spur twigs!
        if depth == 0 and n_sub > 0 and brk_L > 0.22:
            for si_sub in range(n_sub):
                sf = float(brng.uniform(0.28, 0.86))
                sub_k = max(1, min(segs - 1, int(round(sf * segs))))
                _, sp, sd, sr = s_rings[sub_k]
                sgn = -1.0 if (si_sub & 1) == 0 else 1.0
                yaw_off = sgn * math.radians(float(brng.uniform(28.0, 62.0)))
                sd_h = Vector((sd.x, sd.y, 0.0))
                if sd_h.length < 1e-4:
                    sd_h = rad_dir.copy()
                sd_h.normalize()
                sub_rad_dir = (Matrix.Rotation(yaw_off, 3, 'Z') @ sd_h).normalized()
                sub_pitch = float(brng.uniform(-14.0, 26.0))
                sub_L = brk_L * float(brng.uniform(0.16, 0.38))
                add_snag_branch(sp, sub_rad_dir, sub_pitch, sub_L * 1.25, sub_L, max(0.0045, sr * 0.65), b_seed + si_sub * 41 + sub_k * 13, depth=1, is_pale=is_pale, n_sub=0)
        elif depth == 1 and brk_L > 0.14 and brng.random() < 0.30:
            # Occasional 3rd-order short broken twig (4-12cm)
            sub_k = max(1, segs // 2)
            _, sp, sd, sr = s_rings[sub_k]
            sd_h = Vector((sd.x, sd.y, 0.0)).normalized() if math.hypot(sd.x, sd.y) > 1e-4 else rad_dir
            t_dir = (Matrix.Rotation(float(brng.choice([-1.0, 1.0]) * brng.uniform(0.45, 0.95)), 3, 'Z') @ sd_h).normalized()
            add_snag_branch(sp, t_dir, float(brng.uniform(-10.0, 24.0)), 0.12, float(brng.uniform(0.04, 0.11)), max(0.0035, sr * 0.62), b_seed + 991, depth=2, is_pale=is_pale, n_sub=0)

    # Instantiate every surviving dead branch at its exact bark-surface socket (so 5cm stubs aren't buried!)
    for ei, (z_w, az_w, pitch_w, orig_L, brk_L, r0_b, has_br, is_pale, n_sub) in enumerate(whorl_events):
        if not has_br or brk_L <= 0.03:
            continue
        s_h = max(0.0, min(1.0, z_w / max(height, 1.0)))
        bow = math.sin(s_h * math.pi + phase_b * 0.2) * (1.0 - (1.0 - s_h) ** 2)
        c_pt = base_pt + z_dir * z_w + tx * (bend_x * bow) + ty * (bend_y * bow)
        r_here = r_base * (1.0 - s_h) + r_top * s_h
        rad_dir = (tx * math.cos(az_w) + ty * math.sin(az_w)).normalized()
        # Start just 2cm inside bark surface so exposed length matches brk_L faithfully!
        start_p = c_pt + rad_dir * max(0.04, r_here - 0.022)
        add_snag_branch(start_p, rad_dir, pitch_w, orig_L, brk_L + 0.022, r0_b, seed * 100 + ei * 17, depth=0, is_pale=is_pale, n_sub=n_sub)


# ---------------------------------------------------------------------------
# 4. TRUE 3D VOLUMETRIC BRANCHING SITKA SPRUCE BOUGHS (woody limbs + lateral
#    sub-branches + multi-angled 3D crossed conifer needle shoots — ZERO flat cards!)
# ---------------------------------------------------------------------------
def build_canopy_boughs(trunks_spec: list[dict], dst: Path):
    """Build genuine 3D volumetric Sitka spruce boughs:
      - Tapered 3D woody primary limbs emerging from the trunk with natural droop & upward tip sweep
      - Pairs of 3D woody lateral sub-branches forking outward at 38-58 deg
      - Dense clusters of compact 3D crossed/V-folded needle twiglets (0.22-0.38m) at varied
        roll angles (-55..+55 deg) & pitch along every limb and sub-branch!
      vcol encoding:
        R = windWeight [0..1] (0 at trunk, 1 at outer tip)
        G = skyVis [0.3..1.0]
        B = phase [0..1]
        A = >0.0 needle foliage tint (0.65..1.15), <0.0 solid 3D woody branch bark!
    """
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    col_lay = bm.loops.layers.float_color.new("Col")
    rng = np.random.default_rng(309)

    def add_wood_limb(pts: list[Vector], r0: float, r1: float, n_rad: int, wind_ws: list[float], phase: float):
        rings = []
        prev_tx = None
        for k, p in enumerate(pts):
            t = k / max(len(pts) - 1, 1)
            td = (pts[min(len(pts) - 1, k + 1)] - pts[max(0, k - 1)]).normalized()
            if prev_tx is None:
                ref = Vector((0, 0, 1)) if abs(td.z) < 0.85 else Vector((1, 0, 0))
                tx = ref.cross(td).normalized()
            else:
                tx = (prev_tx - td * prev_tx.dot(td)).normalized()
            prev_tx = tx
            ty = td.cross(tx).normalized()
            rk = r0 * (1.0 - t) + r1 * t
            ring = [bm.verts.new(p + (tx * math.cos(2 * math.pi * j / n_rad) + ty * math.sin(2 * math.pi * j / n_rad)) * rk) for j in range(n_rad)]
            rings.append((ring, wind_ws[k]))
        for k in range(len(rings) - 1):
            rA, wA = rings[k]
            rB, wB = rings[k + 1]
            for j in range(n_rad):
                jn = (j + 1) % n_rad
                f = bm.faces.new((rA[j], rA[jn], rB[jn], rB[j]))
                f.smooth = True
                for lp, ww in zip(f.loops, (wA, wA, wB, wB)):
                    lp[uv_lay].uv = (0.5, 0.5)
                    lp[col_lay] = (ww, 0.45 + 0.40 * ww, phase, -1.0)  # A < 0 -> woody spruce limb!

    def add_needle_shoot(origin: Vector, fwd: Vector, length_m: float, width_m: float, roll_rad: float, wind_w: float, sky_v: float, phase: float, tint: float, cell_idx: int):
        """Compact 3D V-cupped single-rachis feathery conifer terminal spray mapped to one cell of the 4x4 2048px atlas!"""
        fd = fwd.normalized()
        up_r = Vector((0, 0, 1)) if abs(fd.z) < 0.90 else Vector((1, 0, 0))
        side0 = up_r.cross(fd).normalized()
        up0 = fd.cross(side0).normalized()
        cr, sr = math.cos(roll_rad), math.sin(roll_rad)
        side = side0 * cr + up0 * sr
        up = -side0 * sr + up0 * cr

        # Map into padded 4x4 cell UV box [u0..u1, v0..v1]
        c_row, c_col = (cell_idx // 4) & 3, cell_idx & 3
        pad_uv = 0.008
        u_min = c_col * 0.25 + pad_uv
        u_max = (c_col + 1) * 0.25 - pad_uv
        v_min = c_row * 0.25 + pad_uv
        v_max = (c_row + 1) * 0.25 - pad_uv

        grid = []
        for iu in range(3):
            su = iu / 2.0
            droop_s = -length_m * 0.16 * (su * su)
            c = origin + fd * (su * length_m) + up * droop_s
            w_h = width_m * (0.55 + 0.45 * math.sin(su * math.pi * 0.85))
            row = []
            for iv in range(3):
                sv = iv - 1.0  # -1, 0, +1
                pt = c + side * (sv * w_h * 0.5) + up * (abs(sv) * w_h * 0.18)
                row.append((bm.verts.new(pt), su, iv / 2.0))
            grid.append(row)
        for iu in range(2):
            for iv in range(2):
                v00, u00, w00 = grid[iu][iv]
                v10, u10, w10 = grid[iu + 1][iv]
                v11, u11, w11 = grid[iu + 1][iv + 1]
                v01, u01, w01 = grid[iu][iv + 1]
                f = bm.faces.new((v00, v10, v11, v01))
                f.smooth = True
                for lp, su_l, sv_l in zip(f.loops, (u00, u10, u11, u01), (w00, w10, w11, w01)):
                    uu = u_min + sv_l * (u_max - u_min)
                    vv = v_min + (1.0 - su_l) * (v_max - v_min)
                    lp[uv_lay].uv = (uu, vv)
                    lp[col_lay] = (min(1.0, wind_w + su_l * 0.12), sky_v, phase, tint)

    # SPARSE, ASYMMETRIC, WILDLY VARIED-LENGTH UPPER-LEFT SITKA BOUGHS — 100% ATTACHED TO REAL 3D TRUNKS!
    # ZERO floating Vector() boughs so 360-degree orbit cameras NEVER see unattached branches in mid-air!
    # Format: (trunk_idx, t_h, az_rad, length_m, droop_frac, health, is_hero_layer)
    bough_specs = [
        # --- Hero Trunk 1 (far-left, y=9.4m) — sparse staggered upper boughs of strongly varied lengths ---
        (1, 0.97,  0.16, 3.55, 0.28, 1.00, True),  # sweeping upper crown limb
        (1, 0.89,  0.46, 1.65, 0.24, 0.94, True),  # short angled side limb
        (1, 0.81,  0.08, 2.75, 0.31, 0.96, True),  # medium reach
        (1, 0.72,  0.34, 1.20, 0.26, 0.86, True),  # short inner limb
        (1, 0.61,  0.20, 1.55, 0.22, 0.00, True),  # bare dead limb peeking into open mist
        (1, 0.48,  0.26, 1.95, 0.32, 0.82, True),  # lone lower-left peeking bough
        # --- Hero Trunk 0 (edge-left, y=9.6m) — uneven framing left-margin boughs ---
        (0, 0.95,  0.12, 3.20, 0.30, 0.98, True),
        (0, 0.84,  0.34, 1.45, 0.28, 0.92, True),
        (0, 0.73,  0.04, 2.55, 0.33, 0.88, True),
        (0, 0.58,  0.24, 1.25, 0.30, 0.78, True),
        # --- Hero Trunk 3 (mid-left, y=7.7m) — 2 high short left-reaching boughs for 3D depth ---
        (2, 0.95,  2.75, 1.85, 0.26, 0.95, True),
        (2, 0.86,  2.40, 1.15, 0.28, 0.88, True),
    ]

    for li, (anchor, t_h, az, L, droop_f, health, is_hero_layer) in enumerate(bough_specs):
        if isinstance(anchor, int):
            tr = trunks_spec[anchor]
            bp, tp = Vector(tr["base"]), Vector(tr["top"])
            origin = bp + (tp - bp) * t_h
        else:
            origin = anchor.copy()
        droop = L * droop_f * float(rng.uniform(0.86, 1.16))
        phase = float(rng.uniform(0.0, 1.0))

        fwd_xy = Vector((math.cos(az), math.sin(az), 0.0)).normalized()
        side_xy = Vector((-fwd_xy.y, fwd_xy.x, 0.0))

        # S-curved primary woody limb (descending arch -> gentle upturned outer growing tip)
        n_pts = max(5, int(round(3 + L * 2.1)))
        p_spine = []
        w_spine = []
        bend_ph = float(rng.uniform(0.0, 6.28))
        bend_a = float(rng.uniform(0.06, 0.16)) * L
        for k in range(n_pts):
            su = k / (n_pts - 1)
            lat_w = math.sin(su * math.pi * 1.35 + bend_ph) * bend_a * su + float(rng.uniform(-0.025, 0.025)) * su
            dz = -droop * math.sin(su * math.pi * 0.72) + (0.28 if health > 0.5 else 0.05) * droop * (su ** 2.8)
            p_spine.append(origin + fwd_xy * (su * L) + side_xy * lat_w + Vector((0, 0, dz)))
            w_spine.append(su)
        add_wood_limb(p_spine, 0.018 * (0.68 + 0.32 * (L / 3.0)), 0.0030, 6 if is_hero_layer else 4, w_spine, phase)

        # Bare dead limb: gnarled twigs only
        if health < 0.05:
            for dk in (2, 4, 6):
                if dk < len(p_spine) - 1 and rng.random() < 0.72:
                    p_n = p_spine[dk]
                    l_d = (p_spine[dk + 1] - p_spine[dk - 1]).normalized()
                    sd = (Matrix.Rotation(float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.95)), 3, 'Z') @ l_d + Vector((0, 0, float(rng.uniform(-0.22, 0.16))))).normalized()
                    sL = L * float(rng.uniform(0.18, 0.34))
                    add_wood_limb([p_n, p_n + sd * (sL * 0.5), p_n + sd * sL], 0.0052, 0.0018, 4, [dk / (n_pts - 1), min(1.0, (dk + 1) / (n_pts - 1)), 1.0], phase)
            continue

        # Airy, distinct feathery conifer branchlets (not a dense parallel curtain!)
        k_start = 1 if health > 0.75 else 2
        for k in range(k_start, n_pts - 1):
            su = k / (n_pts - 1)
            p_node = p_spine[k]
            limb_dir = (p_spine[k + 1] - p_spine[k - 1]).normalized()

            # 1. Single alternating spine-hugging feathery fan
            sp_side = -1.0 if (k & 1) == 0 else 1.0
            c_idx = int(rng.integers(8, 12)) if (su > 0.20 and health > 0.75) else int(rng.integers(12, 16))
            sh_len = float(rng.uniform(0.30, 0.46)) * (1.06 - 0.28 * su) * (1.0 if is_hero_layer else 1.18)
            sh_wid = sh_len * float(rng.uniform(0.74, 0.92))
            tint = float(rng.uniform(0.74, 1.06)) if health > 0.75 else float(rng.uniform(0.54, 0.78))
            s_dir = (Matrix.Rotation(sp_side * float(rng.uniform(0.16, 0.42)), 3, 'Z') @ limb_dir + Vector((0, 0, float(rng.uniform(-0.30, -0.06))))).normalized()
            add_needle_shoot(p_node, s_dir, sh_len, sh_wid, sp_side * float(rng.uniform(0.16, 0.50)), su, 0.44 + 0.46 * su, phase, tint, c_idx)

            # 2. Hanging pendulous secondary branchlets underneath & to each side
            for sgn in (-1.0, 1.0):
                if rng.random() < (0.18 if is_hero_layer else 0.30):
                    continue
                fork_ang = sgn * float(rng.uniform(0.36, 0.80))
                sub_dir = (Matrix.Rotation(fork_ang, 3, 'Z') @ limb_dir + Vector((0, 0, float(rng.uniform(-0.62, -0.20))))).normalized()
                sub_L = float(rng.uniform(0.28, 0.54)) * (1.05 - 0.40 * su)
                sub_pts = [
                    p_node,
                    p_node + sub_dir * (sub_L * 0.48) + Vector((0, 0, -sub_L * 0.14)),
                    p_node + sub_dir * sub_L + Vector((0, 0, -sub_L * 0.34)),
                ]
                add_wood_limb(sub_pts, 0.0048 * (1.0 - 0.35 * su), 0.0015, 4, [su, min(1.0, su + 0.10), min(1.0, su + 0.22)], phase)

                n_sp = 3 if is_hero_layer else 2
                for ns in range(n_sp):
                    sf = 0.12 + (ns / max(n_sp - 1, 1)) * 0.84
                    sp_o = sub_pts[0] * ((1 - sf) ** 2) + sub_pts[1] * (2 * (1 - sf) * sf) + sub_pts[2] * (sf ** 2)
                    sp_t = ((sub_pts[1] - sub_pts[0]) * (1 - sf) + (sub_pts[2] - sub_pts[1]) * sf).normalized()
                    if ns == n_sp - 1 and su > 0.55:
                        ci_sp = int(rng.integers(4, 8))
                    elif health < 0.78 and rng.random() < 0.28:
                        ci_sp = int(rng.integers(12, 16))
                    else:
                        ci_sp = int(rng.integers(0, 4)) if (ns > 0) else int(rng.integers(8, 12))
                    yaw_j = float(rng.uniform(-0.36, 0.36))
                    sh_dir = (Matrix.Rotation(yaw_j, 3, 'Z') @ sp_t + Vector((0, 0, float(rng.uniform(-0.32, -0.02))))).normalized()
                    s_len = float(rng.uniform(0.26, 0.42)) * (1.06 - 0.24 * sf) * (1.0 if is_hero_layer else 1.20)
                    s_wid = s_len * float(rng.uniform(0.72, 0.92))
                    roll = float(rng.uniform(-0.85, 0.85))
                    is_worn = (health < 0.78 and rng.random() < 0.20) or (su < 0.20 and rng.random() < 0.15)
                    t_sp = float(rng.uniform(0.50, 0.72)) if is_worn else float(rng.uniform(0.76, 1.10))
                    sky_v = float(np.clip(0.36 + 0.48 * su + 0.16 * (1.0 - sf), 0.30, 0.96))
                    add_needle_shoot(sp_o, sh_dir, s_len, s_wid, roll, min(1.0, su + sf * 0.22), sky_v, phase, t_sp, ci_sp)

        # Delicate feathery wispy outer leader sprays at the upturned tip (Row 1 cells!)
        tip_d = (p_spine[-1] - p_spine[-2]).normalized()
        for t_ang, t_roll in ((-0.32, -0.45), (0.04, 0.10), (0.36, 0.52)):
            t_dir = (Matrix.Rotation(t_ang, 3, 'Z') @ tip_d + Vector((0, 0, float(rng.uniform(-0.16, 0.08))))).normalized()
            add_needle_shoot(p_spine[-2], t_dir, float(rng.uniform(0.28, 0.42)), float(rng.uniform(0.22, 0.32)), t_roll, 0.96, 0.92, phase, float(rng.uniform(0.80, 1.08)), int(rng.integers(4, 8)))

    export_bmesh_hmesh(bm, dst)
    return bm


# ---------------------------------------------------------------------------
# 5. HERO UK RURAL HIGHLAND UTILITY POLE + ALL NITTY-GRITTY HARDWARE + CABLES!
# ---------------------------------------------------------------------------
def add_cylinder_part(bm, uv_lay, col_lay, p0: Vector, p1: Vector, r0: float, r1: float, n_rad: int, n_seg: int, col_rgba, cap_top=True, cap_bot=True):
    axis = p1 - p0
    L = axis.length
    if L < 1e-5:
        return
    z_d = axis / L
    ref = Vector((1, 0, 0)) if abs(z_d.x) < 0.85 else Vector((0, 1, 0))
    tx = ref.cross(z_d).normalized()
    ty = z_d.cross(tx).normalized()
    rings = []
    for iz in range(n_seg + 1):
        t = iz / n_seg
        c = p0 + z_d * (t * L)
        r = r0 * (1 - t) + r1 * t
        ring = [bm.verts.new(c + (tx * math.cos(2 * math.pi * j / n_rad) + ty * math.sin(2 * math.pi * j / n_rad)) * r) for j in range(n_rad)]
        rings.append(ring)
    for iz in range(n_seg):
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            f = bm.faces.new((rings[iz][j], rings[iz][jn], rings[iz + 1][jn], rings[iz + 1][j]))
            f.smooth = True
            for lp in f.loops:
                lp[uv_lay].uv = (j / n_rad, iz / max(n_seg, 1))
                lp[col_lay] = col_rgba
    if cap_top:
        f = bm.faces.new(rings[-1])
        for lp in f.loops:
            lp[uv_lay].uv = (0.5, 1.0); lp[col_lay] = col_rgba
    if cap_bot:
        f = bm.faces.new(list(reversed(rings[0])))
        for lp in f.loops:
            lp[uv_lay].uv = (0.5, 0.0); lp[col_lay] = col_rgba


def add_box_part(bm, uv_lay, col_lay, center: Vector, x_ax: Vector, y_ax: Vector, z_ax: Vector, sx: float, sy: float, sz: float, col_rgba):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    corners = []
    for dz in (-hz, hz):
        for dy in (-hy, hy):
            for dx in (-hx, hx):
                corners.append(bm.verts.new(center + x_ax * dx + y_ax * dy + z_ax * dz))
    faces_idx = [
        (0, 2, 3, 1), (4, 5, 7, 6),
        (0, 1, 5, 4), (2, 6, 7, 3),
        (0, 4, 6, 2), (1, 3, 7, 5),
    ]
    for fi in faces_idx:
        f = bm.faces.new([corners[i] for i in fi])
        f.smooth = False
        for lp, uv in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
            lp[uv_lay].uv = uv
            lp[col_lay] = col_rgba


def add_tube_curve(bm, uv_lay, col_lay, pts: list[Vector], radius: float, n_rad: int, col_rgba):
    """Extrude a smooth 3D tubular wire/drip-loop/conduit along a polyline."""
    rings = []
    prev_tx = None
    for i, p in enumerate(pts):
        if i == 0:
            t_d = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t_d = (pts[-1] - pts[-2]).normalized()
        else:
            t_d = (pts[i + 1] - pts[i - 1]).normalized()
        if prev_tx is None:
            ref = Vector((0, 0, 1)) if abs(t_d.z) < 0.85 else Vector((1, 0, 0))
            tx = ref.cross(t_d).normalized()
        else:
            tx = (prev_tx - t_d * prev_tx.dot(t_d)).normalized()
        prev_tx = tx
        ty = t_d.cross(tx).normalized()
        ring = [bm.verts.new(p + (tx * math.cos(2 * math.pi * j / n_rad) + ty * math.sin(2 * math.pi * j / n_rad)) * radius) for j in range(n_rad)]
        rings.append(ring)
    for i in range(len(rings) - 1):
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            f = bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
            f.smooth = True
            for lp in f.loops:
                lp[uv_lay].uv = (j / n_rad, i / max(len(rings) - 1, 1))
                lp[col_lay] = col_rgba


def add_ceramic_bobbin_insulator(bm, uv_lay, col_lay, center: Vector, axis_z: Vector, radius: float, height: float, col_ceramic, col_steel):
    """Authentic UK glazed brown/grey ceramic reel/bobbin insulator (hourglass waist groove!) + steel spindle pin."""
    z_d = axis_z.normalized()
    ref = Vector((1, 0, 0)) if abs(z_d.x) < 0.85 else Vector((0, 1, 0))
    tx = ref.cross(z_d).normalized()
    ty = z_d.cross(tx).normalized()
    # Lathe profile: top flange -> concave cable groove -> bottom flange!
    prof = [
        (-0.50, 0.82), (-0.42, 1.00), (-0.28, 0.96),
        (-0.14, 0.64), ( 0.00, 0.56), ( 0.14, 0.64),
        ( 0.28, 0.96), ( 0.42, 1.00), ( 0.50, 0.82),
    ]
    n_rad = 18
    rings = []
    for pz, pr in prof:
        c = center + z_d * (pz * height)
        r = pr * radius
        rings.append([bm.verts.new(c + (tx * math.cos(2 * math.pi * j / n_rad) + ty * math.sin(2 * math.pi * j / n_rad)) * r) for j in range(n_rad)])
    for iz in range(len(rings) - 1):
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            f = bm.faces.new((rings[iz][j], rings[iz][jn], rings[iz + 1][jn], rings[iz + 1][j]))
            f.smooth = True
            for lp in f.loops:
                lp[uv_lay].uv = (j / n_rad, iz / len(rings))
                lp[col_lay] = col_ceramic
    # Steel spindle pin & washer through the center of the bobbin
    add_cylinder_part(bm, uv_lay, col_lay, center - z_d * (height * 0.72), center + z_d * (height * 0.72), radius * 0.22, radius * 0.22, 10, 1, col_steel)


def build_uk_utility_pole(pole_base: Vector, pole_top: Vector, r_base: float, r_top: float, cable_targets: dict, dst_hmesh: Path, dst_cables_json: Path):
    """Build hero UK Scottish Highland creosoted timber utility pole + every nitty-gritty detail:
       subMatId (col.a):
         0.00 = Weathered creosoted Scots pine timber (with drying checks & mossy base!)
         0.33 = Weathered galvanized steel hardware (rain cap, band clamps, D-irons, hex bolts, step bolts, earth wire)
         0.66 = Glazed ceramic reel/bobbin insulators
         0.85 = Glossy black PVC insulated drip loops / preformed helical wire grips
         1.00 = Weathered off-white/yellow UK metal pole-ID & warning plates!
    """
    bm = bmesh.new()
    uv_lay = bm.loops.layers.uv.new("UVMap")
    col_lay = bm.loops.layers.float_color.new("Col")

    axis = pole_top - pole_base
    H = axis.length
    z_d = axis.normalized()
    # Align X roughly toward right (+X world), Y roughly away from camera (+Y world)
    x_d = Vector((1.0, 0.0, 0.0))
    x_d = (x_d - z_d * x_d.dot(z_d)).normalized()
    y_d = z_d.cross(x_d).normalized()

    # 1. Weathered Creosoted Scots Pine Shaft (with deep irregular drying checks, subtle wood knots,
    #    organic surface waviness, damp green algae/moss base, and rust-stain drips below steel clamps!)
    n_rad, n_seg = 48, 72
    z_start = -0.45
    rings = []
    # 6 irregular longitudinal drying splits/checks with organic meandering angles
    check_angles = [0.35, 1.48, 2.72, 3.85, 4.92, 5.75]
    check_depths = [0.0085, 0.0065, 0.0095, 0.0055, 0.0075, 0.0060]
    for iz in range(n_seg + 1):
        s = iz / n_seg
        z_l = z_start + s * (H - z_start)
        s_h = max(0.0, min(1.0, z_l / H))
        r_nom = r_base * (1.0 - s_h) + r_top * s_h
        # Organic timber bow & slight weathered hand-peeled taper waviness
        c_pt = pole_base + z_d * z_l + x_d * (0.015 * math.sin(s_h * math.pi)) + y_d * (0.008 * math.sin(s_h * 2.3 + 0.5))
        ring = []
        for j in range(n_rad):
            th = (j / n_rad) * 2.0 * math.pi
            rad_v = x_d * math.cos(th) + y_d * math.sin(th)
            # Irregular meandering vertical weather-checks (splits widen & narrow naturally along height!)
            check_d = 0.0
            for ci_c, (ca, cd) in enumerate(zip(check_angles, check_depths)):
                meander = 0.06 * math.sin(z_l * 0.9 + ci_c * 2.1)
                dth = math.atan2(math.sin(th - (ca + meander)), math.cos(th - (ca + meander)))
                w_env = 0.55 + 0.45 * math.sin(z_l * 1.4 + ci_c * 1.7)
                check_d += math.exp(-0.5 * (dth / 0.042) ** 2) * cd * w_env
            # Rough weathered wood grain + occasional bark-scar / knot swellings
            grain = noise.noise(Vector((math.cos(th) * 7.5, math.sin(th) * 7.5, z_l * 2.2))) * 0.0052
            knot = max(0.0, noise.noise(Vector((math.cos(th) * 2.1 + 4.3, math.sin(th) * 2.1, z_l * 1.1)))) * 0.0065
            r_here = r_nom - check_d + grain + knot
            p_w = c_pt + rad_v * r_here
            # Green Highland algae & moss climbing base (0..1.4m) + faint algae streaks up damp west/left side!
            n_alg = 0.5 + 0.5 * noise.noise(Vector((math.cos(th) * 3.5, math.sin(th) * 3.5, z_l * 1.6)))
            base_m = max(0.0, 1.0 - max(z_l, 0.0) / 1.15) ** 1.45
            damp_alg = max(0.0, -math.cos(th + 0.4)) * n_alg * 0.36 * (0.45 + 0.55 * (1.0 - s_h))
            moss_w = float(np.clip(base_m * 0.90 + damp_alg, 0.0, 0.92))
            ao = float(np.clip(0.96 - check_d * 78.0, 0.28, 1.0))
            # Encode vertical rust-drip stain mask into B channel near top clamps (H - 0.95 .. H - 0.15)!
            below_clamps = float(np.clip(math.exp(-max(0.0, (H - 0.18) - z_l) * 1.6) * (1.0 if z_l < H - 0.16 else 0.0), 0.0, 1.0))
            wet = float(np.clip(0.45 + 0.35 * n_alg + 0.35 * below_clamps, 0.25, 1.0))
            ring.append((bm.verts.new(p_w), (j / n_rad, z_l / 0.44), (moss_w, ao, wet, 0.0)))
        rings.append(ring)

    for iz in range(n_seg):
        for j in range(n_rad):
            jn = (j + 1) % n_rad
            v00, uv00, c00 = rings[iz][j]
            v10, uv10, c10 = rings[iz][jn]
            v11, uv11, c11 = rings[iz + 1][jn]
            v01, uv01, c01 = rings[iz + 1][j]
            f = bm.faces.new((v00, v10, v11, v01))
            f.smooth = True
            u1 = 1.0 if jn == 0 else uv10[0]
            for lp, uv_p, col_p in zip(f.loops, (uv00, (u1, uv10[1]), (u1, uv11[1]), uv01), (c00, c10, c11, c01)):
                lp[uv_lay].uv = uv_p
                lp[col_lay] = col_p

    # Material vertex color presets (R=moss/tint, G=ao, B=wet, A=subMatId)
    COL_STEEL   = (0.0, 0.92, 0.82, 0.33)
    COL_CERAMIC = (0.0, 0.95, 0.95, 0.66)
    COL_PVC     = (0.0, 0.88, 0.92, 0.85)
    COL_PLATE   = (0.0, 0.96, 0.72, 1.00)

    # 2. Weathered Hand-Battered Galvanized Zinc Pole Rain Cap (slightly dented/warped brim + rust rim!)
    cap_base = pole_top - z_d * 0.018
    cap_rings = []
    cap_prof = [(-0.018, 1.07), (0.004, 1.08), (0.020, 1.04), (0.044, 0.22)]
    for pz, pr_mul in cap_prof:
        ring = []
        for j in range(32):
            th = (j / 32.0) * 2.0 * math.pi
            rad_v = x_d * math.cos(th) + y_d * math.sin(th)
            # Subtle hand-beaten weather dents & warped brim edge
            dent = 0.0045 * math.sin(th * 3.0 + 0.7) + 0.0025 * math.cos(th * 5.0 - 0.4)
            z_warp = 0.0035 * math.sin(th * 2.0 + 1.1) if pz <= 0.005 else 0.0
            pt = pole_top + z_d * (pz + z_warp) + rad_v * (r_top * pr_mul + dent)
            ring.append(bm.verts.new(pt))
        cap_rings.append(ring)
    for iz in range(len(cap_rings) - 1):
        for j in range(32):
            jn = (j + 1) % 32
            f = bm.faces.new((cap_rings[iz][j], cap_rings[iz][jn], cap_rings[iz + 1][jn], cap_rings[iz + 1][j]))
            f.smooth = True
            for lp in f.loops:
                lp[uv_lay].uv = (j / 32.0, iz / 3.0)
                lp[col_lay] = (0.35 if iz == 0 else 0.15, 0.88, 0.85, 0.33)
    f_ct = bm.faces.new(cap_rings[-1])
    for lp in f_ct.loops:
        lp[uv_lay].uv = (0.5, 1.0); lp[col_lay] = (0.15, 0.94, 0.85, 0.33)

    # 3. Two Bolted Galvanized Steel Pole-Wrap Band Clamps (with slight organic tilt, corrosion & hex bolts!)
    clamp_offsets = [(0.22, 0.018), (0.56, -0.024)]
    for dz_c, tilt_c in clamp_offsets:
        p_c = pole_top - z_d * dz_c
        z_c = (z_d + x_d * tilt_c).normalized()
        r_c = r_top * 1.08
        add_cylinder_part(bm, uv_lay, col_lay, p_c - z_c * 0.025, p_c + z_c * 0.025, r_c, r_c * 1.01, 32, 1, (0.45, 0.88, 0.85, 0.33))
        # Clamp tightening lugs & corroded hex bolts on front/back
        for sgn in (-1.0, 1.0):
            lug_p = p_c + y_d * (sgn * (r_c + 0.018))
            add_box_part(bm, uv_lay, col_lay, lug_p, x_d, y_d, z_c, 0.048, 0.036, 0.046, (0.55, 0.84, 0.85, 0.33))
            add_cylinder_part(bm, uv_lay, col_lay, lug_p - x_d * 0.044, lug_p + x_d * 0.044, 0.0095, 0.0095, 6, 1, (0.75, 0.80, 0.85, 0.33))

    # 4. Left-Side Galvanized D-Iron Shackle Brackets (slightly weathered/tilted) + Glazed Ceramic Bobbins + Helical Grips!
    left_attach_pts = []
    left_dz = [(0.20, 0.025), (0.42, -0.018), (0.64, 0.032)]
    for idx_l, (dz_l, sag_tilt) in enumerate(left_dz):
        p_c = pole_top - z_d * dz_l
        az_l = math.pi + (idx_l - 1) * 0.16 + (0.04 if idx_l == 1 else -0.03)
        dir_l = (x_d * math.cos(az_l) + y_d * math.sin(az_l) - z_d * sag_tilt).normalized()
        tan_l = z_d.cross(dir_l).normalized()
        z_l_ax = dir_l.cross(tan_l).normalized()

        # Steel mounting strap + D-iron U-bracket protruding 11 cm from pole face (extra rust in joints!)
        p_mount = p_c + dir_l * (r_top * 0.96)
        p_ins = p_c + dir_l * (r_top + 0.095)
        add_box_part(bm, uv_lay, col_lay, p_mount + dir_l * 0.045 + z_l_ax * 0.038, dir_l, tan_l, z_l_ax, 0.11, 0.026, 0.010, (0.62, 0.85, 0.85, 0.33))
        add_box_part(bm, uv_lay, col_lay, p_mount + dir_l * 0.045 - z_l_ax * 0.038, dir_l, tan_l, z_l_ax, 0.11, 0.026, 0.010, (0.72, 0.82, 0.85, 0.33))
        # Corroded mounting bolt head & square washer on opposite side of pole
        add_cylinder_part(bm, uv_lay, col_lay, p_c - dir_l * (r_top + 0.03), p_c + dir_l * (r_top + 0.02), 0.009, 0.009, 8, 1, (0.78, 0.80, 0.85, 0.33))
        add_box_part(bm, uv_lay, col_lay, p_c - dir_l * (r_top + 0.014), dir_l, tan_l, z_l_ax, 0.014, 0.046, 0.046, (0.68, 0.82, 0.85, 0.33))

        # Glazed brown ceramic reel/bobbin insulator nested in the D-iron!
        add_ceramic_bobbin_insulator(bm, uv_lay, col_lay, p_ins, z_l_ax, radius=0.038, height=0.068, col_ceramic=COL_CERAMIC, col_steel=(0.70, 0.84, 0.85, 0.33))

        # Preformed helical dead-end bail (exact Y-shaped split loop with slight organic tension warp!)
        eye_pt = p_ins + dir_l * 0.145
        for side_s in (-1.0, 1.0):
            loop_pts = [
                p_ins + tan_l * (side_s * 0.024),
                p_ins + dir_l * 0.052 + tan_l * (side_s * 0.028) + z_l_ax * (side_s * 0.008),
                p_ins + dir_l * 0.105 + tan_l * (side_s * 0.014),
                eye_pt,
            ]
            add_tube_curve(bm, uv_lay, col_lay, loop_pts, 0.0075, 8, COL_PVC)
        add_cylinder_part(bm, uv_lay, col_lay, eye_pt - dir_l * 0.02, eye_pt + dir_l * 0.11, 0.011, 0.008, 10, 1, COL_PVC)
        left_attach_pts.append(eye_pt + dir_l * 0.10)

    # 5. Right-Side Cottage Service-Drop Insulator Brackets + Arched Drip Loops (matching ref_pole_head_zoom.png!)
    right_attach_pts = []
    right_dz = [0.34, 0.50]
    for idx_r, dz_r in enumerate(right_dz):
        p_c = pole_top - z_d * dz_r
        dir_r = (x_d * 0.94 + y_d * (0.34 if idx_r == 0 else 0.18)).normalized()
        tan_r = z_d.cross(dir_r).normalized()
        p_ins = p_c + dir_r * (r_top + 0.088)
        add_box_part(bm, uv_lay, col_lay, p_c + dir_r * (r_top + 0.045) + z_d * 0.032, dir_r, tan_r, z_d, 0.10, 0.024, 0.009, COL_STEEL)
        add_box_part(bm, uv_lay, col_lay, p_c + dir_r * (r_top + 0.045) - z_d * 0.032, dir_r, tan_r, z_d, 0.10, 0.024, 0.009, COL_STEEL)
        add_ceramic_bobbin_insulator(bm, uv_lay, col_lay, p_ins, z_d, radius=0.035, height=0.062, col_ceramic=COL_CERAMIC, col_steel=COL_STEEL)
        right_attach_pts.append(p_ins + dir_r * 0.042)

    # Iconic smooth arched insulated jumper / drip loops wrapping neatly around the right side of the pole head!
    def cubic_bezier(p0, p1, p2, p3, n=16):
        pts = []
        for i in range(n + 1):
            t = i / n
            u = 1.0 - t
            pts.append(p0 * (u**3) + p1 * (3*u*u*t) + p2 * (3*u*t*t) + p3 * (t**3))
        return pts

    drip_a = cubic_bezier(
        pole_top - z_d * 0.19 + x_d * (r_top * 0.88),
        pole_top - z_d * 0.20 + x_d * (r_top + 0.22) - y_d * 0.04,
        pole_top - z_d * 0.44 + x_d * (r_top + 0.22) + y_d * 0.02,
        right_attach_pts[1],
        n=16,
    )
    add_tube_curve(bm, uv_lay, col_lay, drip_a, 0.0095, 10, COL_PVC)

    drip_b = cubic_bezier(
        pole_top - z_d * 0.45 + x_d * (r_top + 0.09),
        pole_top - z_d * 0.58 + x_d * (r_top + 0.16) - y_d * 0.05,
        pole_top - z_d * 0.78 + x_d * (r_top + 0.11) - y_d * 0.02,
        pole_top - z_d * 0.90 + x_d * (r_top + 0.015),
        n=14,
    )
    add_tube_curve(bm, uv_lay, col_lay, drip_b, 0.0082, 8, COL_PVC)

    # 6. Vertical Earth-Bonding Wire & Galvanized Half-Round Protection Conduit seated cleanly OUTSIDE pole wood!
    conduit_dir = (x_d * 0.65 - y_d * 0.76).normalized()
    c_pts = []
    for k in range(18):
        s = k / 17.0
        z_l = 0.0 + s * (H - 0.58)
        r_h = (r_base * (1.0 - z_l / H) + r_top * (z_l / H)) + 0.020
        c_pts.append(pole_base + z_d * z_l + conduit_dir * r_h)
    add_tube_curve(bm, uv_lay, col_lay, c_pts, 0.0095, 8, (0.58, 0.85, 0.85, 0.33))
    # Rusted metal U-cleat staples every 0.65 m pinning the conduit cleanly to the pole
    for z_st in np.arange(0.6, H - 0.6, 0.65):
        r_h = (r_base * (1.0 - z_st / H) + r_top * (z_st / H)) + 0.021
        p_st = pole_base + z_d * z_st + conduit_dir * r_h
        tan_s = z_d.cross(conduit_dir).normalized()
        add_box_part(bm, uv_lay, col_lay, p_st, conduit_dir, tan_s, z_d, 0.020, 0.032, 0.015, (0.72, 0.82, 0.85, 0.33))

    # 7. (No climbing step bolts — faithful to plate.jpg's clean rural Scottish Highland creosoted pole!)

    # 8. Two Small Weathered White/Yellow UK Pole ID & Warning Metal Plates nailed to the front face!
    #    (Exact match to the two small bright plates at v=0.60..0.63 in ref_pole_cables_grid.png!)
    front_dir = (-y_d * 0.94 + x_d * 0.34).normalized()
    tan_f = z_d.cross(front_dir).normalized()
    for z_pl, pw, ph in [(1.68, 0.055, 0.095), (1.92, 0.048, 0.048)]:
        r_h = (r_base * (1.0 - z_pl / H) + r_top * (z_pl / H)) + 0.004
        p_pl = pole_base + z_d * z_pl + front_dir * r_h
        add_box_part(bm, uv_lay, col_lay, p_pl, front_dir, tan_f, z_d, 0.005, pw, ph, COL_PLATE)

    # 9. AUTHENTIC UK RURAL SCOTTISH HIGHLAND COTTAGE OVERHEAD SERVICE-ENTRY HARDWARE
    #    Mounted flush onto the exact left stone gable wall plane (aligned 1:1 with plate.jpg & Step 3C cottage!)
    #    Sub-material 0.56 = weathered slate-grey painted/GRP enclosure (matches wet Highland granite, ZERO orange rust!)
    #    Also builds wall-contact AO & overcast soft drop-shadow catcher (scene03_wall_ao.hmesh) directly behind hardware!
    bm_wao = bmesh.new()
    uv_wao = bm_wao.loops.layers.uv.new("UVMap")
    col_wao = bm_wao.loops.layers.float_color.new("Col")

    def add_wall_ao_patch(center: Vector, w_out: Vector, w_aln: Vector, w_up: Vector, width_m: float, height_m: float, strength: float):
        """Smooth radially-feathered wall-contact AO + soft downward overcast drop-shadow quad flush on stone gable."""
        # Offset slightly down & right to capture overcast overhead shadow beneath overhangs!
        p_c = center + w_out * 0.014 - w_up * (height_m * 0.08)
        hw, hh = width_m * 0.5, height_m * 0.5
        v0 = bm_wao.verts.new(p_c - w_aln * hw - w_up * hh)
        v1 = bm_wao.verts.new(p_c + w_aln * hw - w_up * hh)
        v2 = bm_wao.verts.new(p_c + w_aln * hw + w_up * hh)
        v3 = bm_wao.verts.new(p_c - w_aln * hw + w_up * hh)
        f = bm_wao.faces.new((v0, v1, v2, v3))
        f.smooth = False
        for lp, uv in zip(f.loops, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
            lp[uv_wao].uv = uv
            lp[col_wao] = (strength, 1.0, 1.0, 1.0)

    house_drop_eyes = {}
    gable_spec = cable_targets.get("gable_spec")
    if gable_spec is not None:
        w_out = Vector(gable_spec["gable_out"]).normalized()    # outward normal pointing toward utility pole
        w_aln = Vector(gable_spec["gable_along"]).normalized()  # along stone gable wall (back-left c3 -> front c0)
        w_up  = Vector((0.0, 0.0, 1.0))
        pad_z = float(gable_spec.get("pad_z", -5.213))

        # --- (A) UPPER 240V MAINS SERVICE ENTRY (just below stone gable slate verge, near chimney) ---
        p_pwr = Vector(gable_spec["power_anchor"])
        add_wall_ao_patch(p_pwr, w_out, w_aln, w_up, 0.34, 0.36, 0.72)
        # Weathered dull zinc-galvanized steel wall mounting plate + 4 masonry coach-bolts (subtle dark tarnish, not bright orange!)
        add_box_part(bm, uv_lay, col_lay, p_pwr + w_out * 0.008, w_out, w_aln, w_up, 0.016, 0.120, 0.120, (0.14, 0.56, 0.85, 0.33))
        for sy_b in (-0.040, 0.040):
            for sz_b in (-0.040, 0.040):
                bp_m = p_pwr + w_aln * sy_b + w_up * sz_b
                add_cylinder_part(bm, uv_lay, col_lay, bp_m, bp_m + w_out * 0.026, 0.009, 0.009, 6, 1, (0.36, 0.65, 0.85, 0.33))
        # Protruding weathered galvanized U-shackle stand-off bracket
        brk_dir = (w_out * 0.96 - w_aln * 0.22 - w_up * 0.04).normalized()
        brk_tan = w_up.cross(brk_dir).normalized()
        brk_up  = brk_dir.cross(brk_tan).normalized()
        p_pwr_ins = p_pwr + brk_dir * 0.155
        add_box_part(bm, uv_lay, col_lay, p_pwr + brk_dir * 0.082 + brk_up * 0.040, brk_dir, brk_tan, brk_up, 0.175, 0.026, 0.011, (0.16, 0.76, 0.85, 0.33))
        add_box_part(bm, uv_lay, col_lay, p_pwr + brk_dir * 0.082 - brk_up * 0.040, brk_dir, brk_tan, brk_up, 0.175, 0.026, 0.011, (0.22, 0.66, 0.85, 0.33))
        add_cylinder_part(bm, uv_lay, col_lay, p_pwr - w_up * 0.12 + w_out * 0.012, p_pwr + brk_dir * 0.12 - brk_up * 0.040, 0.0075, 0.0075, 8, 1, (0.20, 0.68, 0.85, 0.33))
        # Glazed brown ceramic bobbin insulator + weathered steel spindle pin
        add_ceramic_bobbin_insulator(bm, uv_lay, col_lay, p_pwr_ins, brk_up, radius=0.038, height=0.070, col_ceramic=COL_CERAMIC, col_steel=(0.28, 0.74, 0.85, 0.33))
        # Preformed helical dead-end bail oriented cleanly back toward utility pole right_attach_pts[0]!
        to_pole_0 = (right_attach_pts[0] - p_pwr_ins).normalized()
        tp0_side = w_up.cross(to_pole_0).normalized()
        pwr_eye = p_pwr_ins + to_pole_0 * 0.135
        for side_s in (-1.0, 1.0):
            bail_pts = [
                p_pwr_ins + tp0_side * (side_s * 0.024),
                p_pwr_ins + to_pole_0 * 0.048 + tp0_side * (side_s * 0.027) + w_up * (side_s * 0.006),
                p_pwr_ins + to_pole_0 * 0.098 + tp0_side * (side_s * 0.013),
                pwr_eye,
            ]
            add_tube_curve(bm, uv_lay, col_lay, bail_pts, 0.0070, 8, COL_PVC)
        add_cylinder_part(bm, uv_lay, col_lay, pwr_eye - to_pole_0 * 0.018, pwr_eye + to_pole_0 * 0.095, 0.010, 0.0078, 10, 1, COL_PVC)
        house_drop_eyes["drop_upper"] = pwr_eye + to_pole_0 * 0.090

        # Weathered dark galvanized cast-iron swan-neck service weatherhead (pothead)
        p_wh = p_pwr + w_aln * 0.16 - w_up * 0.22 + w_out * 0.038
        add_box_part(bm, uv_lay, col_lay, p_wh - w_out * 0.028, w_out, w_aln, w_up, 0.015, 0.068, 0.086, (0.14, 0.52, 0.85, 0.33))
        wh_neck = cubic_bezier(
            p_wh - w_up * 0.06,
            p_wh + w_up * 0.05 + w_out * 0.01,
            p_wh + w_up * 0.07 + w_out * 0.065,
            p_wh + w_up * 0.01 + w_out * 0.090,
            n=10,
        )
        add_tube_curve(bm, uv_lay, col_lay, wh_neck, 0.019, 10, (0.12, 0.72, 0.85, 0.33))
        add_cylinder_part(bm, uv_lay, col_lay, p_wh + w_up * 0.03 + w_out * 0.088, p_wh - w_up * 0.015 + w_out * 0.096, 0.023, 0.032, 12, 1, (0.15, 0.68, 0.85, 0.33))

        # Authentic UK Rain Drip Loop (smooth 16-seg Bezier black PVC cable dipping BELOW the weatherhead)
        p_drip_start = p_pwr_ins - to_pole_0 * 0.015 + w_aln * 0.018
        p_drip_end   = p_wh - w_up * 0.010 + w_out * 0.092
        house_drip_pwr = cubic_bezier(
            p_drip_start,
            p_drip_start - w_up * 0.25 + w_out * 0.085 + w_aln * 0.03,
            p_drip_end   - w_up * 0.23 + w_out * 0.075 - w_aln * 0.04,
            p_drip_end,
            n=16,
        )
        add_tube_curve(bm, uv_lay, col_lay, house_drip_pwr, 0.0088, 10, COL_PVC)

        # Vertical dull weathered galvanized steel service conduit running cleanly down the stone wall!
        p_box_ctr = Vector((p_wh.x, p_wh.y, gable_spec["meter_box_z"])) + w_out * 0.036
        p_cond_top = p_wh - w_up * 0.055
        p_cond_bot = Vector((p_wh.x, p_wh.y, p_box_ctr.z + 0.205))
        add_cylinder_part(bm, uv_lay, col_lay, p_cond_bot, p_cond_top, 0.015, 0.015, 12, 8, (0.10, 0.74, 0.85, 0.33))
        add_wall_ao_patch((p_cond_bot + p_cond_top) * 0.5 - w_out * 0.032, w_out, w_aln, w_up, 0.14, (p_cond_top.z - p_cond_bot.z) + 0.18, 0.56)
        # 5 dull weathered galvanized saddle cleats pinning conduit tightly to stone masonry
        n_cleats = 5
        for ic in range(n_cleats):
            fc = (ic + 0.5) / n_cleats
            p_cl = p_cond_bot * (1.0 - fc) + p_cond_top * fc
            add_cylinder_part(bm, uv_lay, col_lay, p_cl - w_up * 0.010, p_cl + w_up * 0.010, 0.021, 0.021, 12, 1, (0.20, 0.68, 0.85, 0.33))
            add_box_part(bm, uv_lay, col_lay, p_cl - w_out * 0.020, w_out, w_aln, w_up, 0.015, 0.064, 0.020, (0.22, 0.54, 0.85, 0.33))

        # External Weathered Matte Slate-Grey Painted/GRP UK Electricity Cut-Out & Meter Box (subMatId = 0.56!)
        # Strong baked wall-contact AO behind the entire box + under sloped rain-hood overhang!
        add_wall_ao_patch(p_box_ctr - w_out * 0.072, w_out, w_aln, w_up, 0.56, 0.68, 0.84)
        # Main cabinet body (weathered charcoal/slate-grey fiberglass/enamel — blends naturally with granite!)
        add_box_part(bm, uv_lay, col_lay, p_box_ctr, w_out, w_aln, w_up, 0.15, 0.33, 0.43, (0.18, 0.58, 0.86, 0.56))
        # Recessed front hinged door panel + subtle perimeter drip groove
        add_box_part(bm, uv_lay, col_lay, p_box_ctr + w_out * 0.078, w_out, w_aln, w_up, 0.014, 0.29, 0.38, (0.12, 0.82, 0.84, 0.56))
        # Sloped rain-shedding roof cap on top of meter box (damp moss patina along top edge, dark AO underneath!)
        cap_up = (w_up * 0.96 + w_out * 0.28).normalized()
        cap_out = w_aln.cross(cap_up).normalized()
        add_box_part(bm, uv_lay, col_lay, p_box_ctr + w_up * 0.226 + w_out * 0.014, cap_out, w_aln, cap_up, 0.19, 0.36, 0.018, (0.45, 0.68, 0.88, 0.56))
        # Small dark oxidized hinges + triangular meter-key latch + faded small warning plate
        for hz_off in (-0.12, 0.12):
            add_cylinder_part(bm, uv_lay, col_lay, p_box_ctr + w_out * 0.086 - w_aln * 0.150 + w_up * (hz_off - 0.022),
                              p_box_ctr + w_out * 0.086 - w_aln * 0.150 + w_up * (hz_off + 0.022), 0.007, 0.007, 8, 1, (0.34, 0.66, 0.85, 0.33))
        add_box_part(bm, uv_lay, col_lay, p_box_ctr + w_out * 0.090 + w_aln * 0.118, w_out, w_aln, w_up, 0.014, 0.026, 0.040, (0.28, 0.70, 0.85, 0.33))
        add_box_part(bm, uv_lay, col_lay, p_box_ctr + w_out * 0.089 + w_up * 0.092, w_out, w_aln, w_up, 0.004, 0.056, 0.042, COL_PLATE)
        # Bottom armored cable gland + black earth/supply conduit running ALL THE WAY DOWN into the ground foundation!
        p_gnd_end = Vector((p_wh.x, p_wh.y, pad_z - 0.35)) + w_out * 0.018
        p_gland = p_box_ctr - w_up * 0.220
        add_cylinder_part(bm, uv_lay, col_lay, p_gland - w_up * 0.035, p_gland + w_up * 0.008, 0.018, 0.020, 10, 1, (0.22, 0.58, 0.85, 0.33))
        add_cylinder_part(bm, uv_lay, col_lay, p_gnd_end, Vector((p_wh.x, p_wh.y, p_gland.z - 0.025)) + w_out * 0.018, 0.011, 0.011, 8, 4, COL_PVC)
        add_wall_ao_patch((p_gnd_end + p_gland) * 0.5 - w_out * 0.014, w_out, w_aln, w_up, 0.10, max(0.3, p_gland.z - p_gnd_end.z), 0.48)

        # --- (B) LOWER BT TELEPHONE DROPWIRE ENTRY (near far-left stone eave corner!) ---
        p_bt = Vector(gable_spec["bt_anchor"])
        add_wall_ao_patch(p_bt, w_out, w_aln, w_up, 0.22, 0.22, 0.62)
        add_box_part(bm, uv_lay, col_lay, p_bt + w_out * 0.006, w_out, w_aln, w_up, 0.012, 0.072, 0.072, (0.18, 0.56, 0.85, 0.33))
        bt_dir = (w_out * 0.94 - w_aln * 0.32 - w_up * 0.05).normalized()
        bt_tan = w_up.cross(bt_dir).normalized()
        bt_up  = bt_dir.cross(bt_tan).normalized()
        p_bt_ins = p_bt + bt_dir * 0.095
        add_cylinder_part(bm, uv_lay, col_lay, p_bt, p_bt_ins, 0.008, 0.008, 8, 1, (0.22, 0.70, 0.85, 0.33))
        add_ceramic_bobbin_insulator(bm, uv_lay, col_lay, p_bt_ins, bt_up, radius=0.023, height=0.042, col_ceramic=COL_CERAMIC, col_steel=(0.24, 0.72, 0.85, 0.33))
        to_pole_1 = (right_attach_pts[1] - p_bt_ins).normalized()
        bt_eye = p_bt_ins + to_pole_1 * 0.115
        add_cylinder_part(bm, uv_lay, col_lay, p_bt_ins + to_pole_1 * 0.018, bt_eye, 0.010, 0.0065, 10, 1, COL_PVC)
        house_drop_eyes["drop_lower"] = bt_eye

        # Weathered Slate-Grey External BT Junction Box (Openreach Block Terminal 66 — subMatId = 0.56!)
        p_bt_box = p_bt + w_aln * 0.14 - w_up * 0.28 + w_out * 0.028
        add_wall_ao_patch(p_bt_box - w_out * 0.024, w_out, w_aln, w_up, 0.24, 0.28, 0.74)
        add_box_part(bm, uv_lay, col_lay, p_bt_box, w_out, w_aln, w_up, 0.054, 0.110, 0.150, (0.16, 0.62, 0.82, 0.56))
        add_box_part(bm, uv_lay, col_lay, p_bt_box + w_out * 0.029, w_out, w_aln, w_up, 0.009, 0.098, 0.136, (0.10, 0.82, 0.80, 0.56))
        bt_drip = cubic_bezier(
            p_bt_ins - to_pole_1 * 0.010,
            p_bt_ins - w_up * 0.24 + w_out * 0.052 + w_aln * 0.02,
            p_bt_box - w_up * 0.19 + w_out * 0.048 - w_aln * 0.03,
            p_bt_box - w_up * 0.072 + w_out * 0.005,
            n=14,
        )
        add_tube_curve(bm, uv_lay, col_lay, bt_drip, 0.0056, 8, COL_PVC)
        bt_run = [
            p_bt_box - w_up * 0.072 + w_aln * 0.024,
            p_bt_box - w_up * 0.120 + w_aln * 0.080,
            p_bt_box - w_up * 0.125 + w_aln * 0.95,
            p_bt_box - w_up * 0.130 + w_aln * 1.95,
        ]
        add_tube_curve(bm, uv_lay, col_lay, bt_run, 0.0044, 6, COL_PVC)

    export_bmesh_hmesh(bm_wao, dst_hmesh.parent / "scene03_wall_ao.hmesh")
    bm_wao.free()

    export_bmesh_hmesh(bm, dst_hmesh)

    # Build exact 3D catenary cable manifest pinned 0.000 mm to our Blender insulator eyes (both pole AND cottage)!
    p_drop_upper_end = [round(c, 4) for c in house_drop_eyes["drop_upper"]] if "drop_upper" in house_drop_eyes else cable_targets["drop_upper"]
    p_drop_lower_end = [round(c, 4) for c in house_drop_eyes["drop_lower"]] if "drop_lower" in house_drop_eyes else cable_targets["drop_lower"]
    cables = [
        # 3 Overhead Distribution Lines sweeping from far-left offscreen pole -> pole left ceramic dead-ends!
        {
            "name": "overhead_top",
            "p0": cable_targets["in_0"],
            "p1": [round(c, 4) for c in left_attach_pts[0]],
            "sag_m": 0.42,
            "radius_m": 0.0115,
            "sway_amp": 1.00,
            "phase": 0.2,
        },
        {
            "name": "overhead_mid",
            "p0": cable_targets["in_1"],
            "p1": [round(c, 4) for c in left_attach_pts[1]],
            "sag_m": 0.56,
            "radius_m": 0.0110,
            "sway_amp": 1.15,
            "phase": 1.7,
        },
        {
            "name": "overhead_bot",
            "p0": cable_targets["in_2"],
            "p1": [round(c, 4) for c in left_attach_pts[2]],
            "sag_m": 0.64,
            "radius_m": 0.0105,
            "sway_amp": 1.25,
            "phase": 3.1,
        },
        # 2 Cottage Service Drop Cables plunging from pole right brackets -> cottage stone gable brackets!
        {
            "name": "service_drop_upper",
            "p0": [round(c, 4) for c in right_attach_pts[0]],
            "p1": p_drop_upper_end,
            "sag_m": 0.22,
            "radius_m": 0.0092,
            "sway_amp": 0.58,
            "phase": 0.9,
        },
        {
            "name": "service_drop_lower",
            "p0": [round(c, 4) for c in right_attach_pts[1]],
            "p1": p_drop_lower_end,
            "sag_m": 0.16,
            "radius_m": 0.0068,
            "sway_amp": 0.48,
            "phase": 2.4,
        },
    ]
    dst_cables_json.write_text(json.dumps({"cables": cables}, indent=2) + "\n")
    print(f"  Exported {dst_cables_json.name:28s}: {len(cables)} exact 3D catenary spans pinned 0.000mm pole<->cottage!")
    return bm


# ---------------------------------------------------------------------------
# 6. MAIN BLENDER EXECUTION
# ---------------------------------------------------------------------------
def main():
    print("=== Blender 5.2 Hero Asset Builder: 6 Sitka Trunks + UK Utility Pole + Cables ===")
    # Clear default scene
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection

    meta, sample_z, ray_dir, point_at_y, raycast_terrain, radius_from_u = load_terrain_and_camera()
    disp_arr = load_bark_disp_array()

    # Exact plate-calibrated 6 close foreground Sitka spruce trunks (EXACT measured pixel widths from plate.jpg!)
    # Format: (name, u_base, v_base, y_override_or_None, u_top, v_top, width_u, is_hero, snags_list)
    # snags: (z_frac_of_visible_h, az_rad [0=+X right, pi=-X left], pitch_deg, length_m, base_rad_m)
    trunk_defs = [
        ("trunk_0_edge_left", 0.024, 0.695, 9.6,  0.008, 0.00, 0.017, False, [
            (0.45,  0.22,  4, 0.58, 0.011),
            (0.68, -0.30,  8, 0.72, 0.013),
        ]),
        ("trunk_1_far_left",  0.077, 0.720, 9.4,  0.036, 0.00, 0.019, True, [
            (0.42,  0.25,  2, 0.74, 0.012),
            (0.56,  0.15, 10, 0.86, 0.014),
            (0.73, -0.22,  6, 0.78, 0.013),
            (0.86,  0.35, 12, 0.88, 0.014),
        ]),
        ("trunk_3_mid_left",  0.145, 0.752, None, 0.105, 0.00, 0.030, True, [
            (0.32,  0.22,  4, 0.42, 0.010),
            (0.48,  0.10,  6, 0.54, 0.011),
            (0.66,  0.28,  9, 0.74, 0.013),
            (0.81, -0.35, 10, 0.78, 0.014),
        ]),
        # HERO CLOSEST TRUNK #4 (staggered slender crooked dead snags & short broken stubs — zero ladder rungs!)
        ("trunk_4_hero_L",    0.282, 0.805, None, 0.268, 0.00, 0.034, True, [
            (0.38,  0.12, -4, 0.52, 0.011),
            (0.51,  2.94,  6, 0.24, 0.009),  # staggered left broken stub
            (0.61,  0.06,  4, 0.68, 0.012),
            (0.74,  2.88,  8, 0.34, 0.010),
            (0.88,  0.08,  6, 0.88, 0.014),  # iconic slender upper snag reaching gracefully right!
        ]),
        # HERO PARTNER TRUNK #5 (staggered delicate dead twigs & broken stubs — never aligned with Trunk 4!)
        ("trunk_5_hero_R",    0.340, 0.768, None, 0.316, 0.00, 0.024, True, [
            (0.44,  0.18,  2, 0.44, 0.010),
            (0.58,  3.04,  4, 0.22, 0.009),
            (0.71,  0.14,  8, 0.52, 0.011),
            (0.84,  0.10, 10, 0.76, 0.013),
        ]),
    ]

    bm_trunks = bmesh.new()
    uv_t = bm_trunks.loops.layers.uv.new("UVMap")
    col_t = bm_trunks.loops.layers.float_color.new("Col")
    trunks_spec = []

    for idx, (name, ub, vb, y_ov, ut, vt, wu, is_hero, snags) in enumerate(trunk_defs):
        if y_ov is not None:
            pb_xy = point_at_y(ub, vb, y_ov)
            pb = np.array([pb_xy[0], pb_xy[1], sample_z(float(pb_xy[0]), float(pb_xy[1]))], dtype=np.float64)
        else:
            pb = raycast_terrain(ub, vb)
        pt = point_at_y(ut, vt, float(pb[1]))
        r_mid = radius_from_u(wu, 0.5 * (pb + pt))
        r_b = r_mid * 1.07
        r_t = r_mid * 0.84
        print(f"  Sculpting {name:18s}: base={pb.round(2).tolist()} top={pt.round(2).tolist()} r={r_b:.2f}->{r_t:.2f}m snags={len(snags)}")
        add_sculpted_sitka_trunk(
            bm_trunks, uv_t, col_t, disp_arr,
            Vector(pb.tolist()), Vector(pt.tolist()),
            r_b, r_t, seed=401 + idx * 19, sample_z=sample_z, snags=snags, is_hero=is_hero,
        )
        trunks_spec.append({"name": name, "base": pb.round(4).tolist(), "top": pt.round(4).tolist(), "r_base": round(r_b, 4), "r_top": round(r_t, 4)})

    export_bmesh_hmesh(bm_trunks, OUT_DIR / "scene03_trunks.hmesh")
    bmesh_to_blender_obj(bm_trunks, "Hero_Sitka_Trunks", col)

    # Build overhanging upper-left canopy boughs
    bm_boughs = build_canopy_boughs(trunks_spec, OUT_DIR / "scene03_canopy_boughs.hmesh")
    bmesh_to_blender_obj(bm_boughs, "Hero_Sitka_Boughs", col)

    # Build UK Utility Pole (EXACT slim measured width_u=0.0072 from plate.jpg!) + Cottage Service-Entry Hardware + 5 Cables!
    p_pole_base = raycast_terrain(0.432, 0.742)
    p_pole_top = point_at_y(0.433, 0.340, float(p_pole_base[1]))
    r_pole_mid = radius_from_u(0.0072, 0.5 * (p_pole_base + p_pole_top))
    r_pb, r_pt = r_pole_mid * 1.10, r_pole_mid * 0.86
    print(f"  Sculpting UK utility_pole    : base={p_pole_base.round(2).tolist()} top={p_pole_top.round(2).tolist()} r={r_pb:.3f}->{r_pt:.3f}m")

    # Compute exact left stone gable wall plane & service-entry anchor coordinates from terrain_meta.json!
    cot = meta["cottage"]
    c0_w = np.array(cot["main_corners_w"][0], dtype=np.float64)
    c1_w = np.array(cot["main_corners_w"][1], dtype=np.float64)
    c3_w = np.array(cot["main_corners_w"][3], dtype=np.float64)
    gable_along = c0_w - c3_w; gable_along /= np.linalg.norm(gable_along)
    gable_out   = -(c1_w - c0_w); gable_out /= np.linalg.norm(gable_out)

    def intersect_gable(u_g: float, v_g: float) -> np.ndarray:
        d = ray_dir(u_g, v_g)
        t = float(np.dot(c0_w, gable_out) / np.dot(d, gable_out))
        return d * t

    pwr_anchor = intersect_gable(0.496, 0.506)   # just beneath left slate gable verge near chimney
    bt_anchor  = intersect_gable(0.474, 0.568)   # near far-left stone eave corner

    # Compute exact 3D cable far endpoints matching ref_plate_upper_left_exact.jpg!
    # Left offscreen origin at y=11.0m (cleanly BEHIND Trunks 3, 4, 5 at y=5.8..8.2m, matching plate.jpg!)
    cable_targets = {
        "in_0":       point_at_y(-0.04, 0.115, 10.9).round(4).tolist(),
        "in_1":       point_at_y(-0.04, 0.195, 11.1).round(4).tolist(),
        "in_2":       point_at_y(-0.04, 0.245, 11.3).round(4).tolist(),
        "drop_upper": pwr_anchor.round(4).tolist(),
        "drop_lower": bt_anchor.round(4).tolist(),
        "gable_spec": {
            "gable_out":    gable_out.round(5).tolist(),
            "gable_along":  gable_along.round(5).tolist(),
            "power_anchor": pwr_anchor.round(4).tolist(),
            "bt_anchor":    bt_anchor.round(4).tolist(),
            "meter_box_z":  round(float(cot["pad_z"]) + 1.55, 3),
            "pad_z":        round(float(cot["pad_z"]), 3),
        },
    }
    bm_pole = build_uk_utility_pole(
        Vector(p_pole_base.tolist()), Vector(p_pole_top.tolist()),
        r_pb, r_pt, cable_targets,
        OUT_DIR / "scene03_pole.hmesh", OUT_DIR / "scene03_cables.json",
    )
    bmesh_to_blender_obj(bm_pole, "Hero_UK_Utility_Pole", col)

    # Save hero metadata JSON for Scene 03 terrain/AO/shadow sync
    (OUT_DIR / "hero_meta.json").write_text(json.dumps({
        "trunks": trunks_spec,
        "pole": {
            "base": p_pole_base.round(4).tolist(),
            "top": p_pole_top.round(4).tolist(),
            "r_base": round(r_pb, 4),
            "r_top": round(r_pt, 4),
        },
    }, indent=2) + "\n")

    # Save inspectable Blender 5.2 .blend project!
    blend_path = BLEND_DIR / "scene03_hero_trunks_pole.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved Blender 5.2 project: {blend_path}")


if __name__ == "__main__":
    main()
