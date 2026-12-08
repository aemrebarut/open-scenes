#!/usr/bin/env python3
"""Botany V2: First-Principles Hyper-Realistic Dryopteris dilatata (Broad Buckler Fern) Builder.

Runs in Blender 5.2 headless on GPU worker:
  blender/run -b --factory-startup -P scenes/03-forest-house/botany_v2/fern_v2_builder.py -- <out_dir> [config.json]

Key SOTA graphics & botanical techniques implemented (zero shortcuts):
  - Wang et al. (2008) Double-Reflection Rotation-Minimizing Frames (RMF) for stipe, rachis, and costae
    with U-shaped adaxial groove and cleanly capped tapered tips (zero hollow pipes, zero twist pinches)
  - 4096x4096 16-archetype registered 8-map PBR atlas (adaxial/abaxial albedo + sori, MikkTSpace normals,
    Toksvig-coupled roughness, vascular thickness/translucency, Voronoi-dilated sub-pixel alpha)
  - Adaptive contoured subdivided 3D pinnule shells (16x7 grid tightly hugging each archetype contour)
    with per-instance differential-growth edge undulation, revolute margin cupping, torsion, and gravity sag
  - True 3D bicolored lanceolate ramenta scales (dark center + pale papery rim) dense on stipe & rachis
  - Coiled central fiddlehead croziers + collapsed coppery-russet dead last-year fronds
  - Authentic Dryopteris dilatata basal basiscopic pinnule asymmetry + sub-opposite non-uniform spacing
  - OpenPBR two-sided shader (Geometry.Backfacing -> adaxial waxy cuticle + wet coat vs abaxial matte +
    Charlie sheen + sori, coupled with vascular thickness-masked chlorophyll Translucent BSDF)
  - AgX color management, 32 transparent bounces (zero black alpha cards!), grounded woodland floor
  - Exports 5 diagnostic renders: hero_woodland.png, macro_top.png, macro_backlight.png,
    macro_edge_on.png, macro_underside.png + WebGPU BOT3 mesh WITH REAL UVs!
"""
import json
import math
import struct
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = Path(argv[0]).resolve() if len(argv) >= 1 else Path("scenes/03-forest-house/botany_v2/runs/gen01").resolve()
CFG_PATH = Path(argv[1]).resolve() if len(argv) >= 2 else None

ROOT = Path(__file__).resolve().parents[3]
BOT_V2 = ROOT / "scenes/03-forest-house/botany_v2"
ATLAS_DIR = BOT_V2 / "atlas_v1"

# Default generation parameters (mutated cleanly one root cause at a time by hillclimber)
CFG = {
    "seed": 42,
    "atlas_dir": str(ATLAS_DIR),
    "n_live_fronds": 9,
    "n_dead_fronds": 2,
    "n_croziers": 2,
    "companion_crowns": 2,
    "frond_len_mean": 0.70,
    "pinna_pairs": 16,
    "pinnule_grid_u": 9,
    "pinnule_grid_v": 16,
    "pinnule_len_frac": 0.25,
    "pinnule_width_mult": 0.72,
    "pinnule_density_scale": 0.72,
    "coherent_blade": True,
    "costa_rad_scale": 0.38,
    "revolute_cup": 0.14,
    "edge_buckle_amp": 0.06,
    "edge_buckle_freq": 3.2,
    "pinnule_torsion": 0.06,
    "vertex_quilt_disp": 0.0012,
    "normal_strength_top": 0.56,
    "normal_strength_bot": 0.85,
    "adaxial_roughness_add": 0.22,
    "albedo_lift": 1.38,
    "world_patina_strength": 0.38,
    "basal_asym_boost": 1.68,
    "pinnule_missing_prob": 0.035,
    "ramenta_count_per_frond": 150,
    "wetness": 0.14,
    "translucency_strength": 0.52,
    "use_woodland_pbr_floor": True,
    "use_cc0_habitat": True,
    "floor_value_mult": 0.62,
    "hdri_path": str(BOT_V2 / "habitat_cc0/epping_forest_01_2k.exr"),
    "hdri_strength": 1.35,
    "hdri_rot_z": 1.15,
    "sun_energy": 1.45,
    "samples": 64,
    "res_x": 1024,
    "res_y": 1024,
}
if CFG_PATH and CFG_PATH.exists():
    CFG.update(json.loads(CFG_PATH.read_text()))

OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(int(CFG["seed"]))
ATLAS_DIR = Path(CFG["atlas_dir"])
if not ATLAS_DIR.is_absolute():
    ATLAS_DIR = ROOT / ATLAS_DIR
ATLAS_META = json.loads((ATLAS_DIR / "atlas_meta.json").read_text())

# Optional 3D quilted heightfield loaded into NumPy for direct 3D vertex displacement!
HEIGHT_ATLAS = None
_hp = ATLAS_DIR / "height_adaxial.png"
if _hp.exists() and float(CFG.get("vertex_quilt_disp", 0.0)) > 0.0:
    from PIL import Image as _PILImage
    HEIGHT_ATLAS = np.asarray(_PILImage.open(_hp).convert("L"), dtype=np.float32) / 255.0


# ==============================================================================
# 1. Wang et al. (2008) Double-Reflection Rotation-Minimizing Frames (RMF)
# ==============================================================================
def compute_rmf(pts: np.ndarray, init_up: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fourth-order accurate rotation-minimizing frames (T, R, S) along 3D polyline.

    Zero Frenet flips, zero pinched tube joints!
    """
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    T = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        norm = np.linalg.norm(t)
        T[i] = t / max(norm, 1e-12)

    R = np.zeros((n, 3), dtype=np.float64)
    S = np.zeros((n, 3), dtype=np.float64)
    # Initialize R[0] perpendicular to T[0] aligned near world Z (adaxial UP!)
    ref = np.array([0.0, 0.0, 1.0]) if init_up is None else np.asarray(init_up, dtype=np.float64)
    if abs(np.dot(ref, T[0])) > 0.95:
        ref = np.array([1.0, 0.0, 0.0])
    r0 = ref - np.dot(ref, T[0]) * T[0]
    R[0] = r0 / max(np.linalg.norm(r0), 1e-12)
    S[0] = np.cross(T[0], R[0])

    # Double-reflection propagation (Wang et al. 2008, Eq. 5-9)
    for i in range(n - 1):
        v1 = pts[i + 1] - pts[i]
        c1 = float(np.dot(v1, v1))
        if c1 < 1e-14:
            R[i + 1] = R[i]
            S[i + 1] = S[i]
            continue
        rL = R[i] - (2.0 / c1) * np.dot(v1, R[i]) * v1
        tL = T[i] - (2.0 / c1) * np.dot(v1, T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = float(np.dot(v2, v2))
        if c2 < 1e-14:
            r_next = rL
        else:
            r_next = rL - (2.0 / c2) * np.dot(v2, rL) * v2
        # Re-orthogonalize against T[i+1]
        r_next = r_next - np.dot(r_next, T[i + 1]) * T[i + 1]
        R[i + 1] = r_next / max(np.linalg.norm(r_next), 1e-12)
        S[i + 1] = np.cross(T[i + 1], R[i + 1])
    return T, R, S


# ==============================================================================
# 2. Mesh Accumulator with Real UVs, Vertex Colors (Chlorophyll/Age/AO) & Normals
# ==============================================================================
class MeshBuilder:
    def __init__(self, name: str):
        self.name = name
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, ...]] = []
        self.uvs: list[tuple[float, float]] = []      # per-vertex UV (assigned to face loops)
        self.cols: list[tuple[float, float, float, float]] = []  # per-vertex linear RGBA (tint + age)

    def add_chunk(self, verts, faces, uvs, cols):
        base = len(self.verts)
        self.verts.extend((float(v[0]), float(v[1]), float(v[2])) for v in verts)
        self.uvs.extend((float(u[0]), float(u[1])) for u in uvs)
        self.cols.extend((float(c[0]), float(c[1]), float(c[2]), float(c[3])) for c in cols)
        for f in faces:
            self.faces.append(tuple(base + int(i) for i in f))

    def to_blender_obj(self, material) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(self.name)
        mesh.from_pydata(self.verts, [], self.faces)
        mesh.update()

        # Assign per-loop UVs cleanly
        uv_layer = mesh.uv_layers.new(name="UVMap")
        uv_data = uv_layer.data
        uvs_arr = self.uvs
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                vi = mesh.loops[li].vertex_index
                uv_data[li].uv = uvs_arr[vi]

        # Assign per-vertex linear color attribute ("TintAge")
        col_attr = mesh.color_attributes.new(name="TintAge", type="FLOAT_COLOR", domain="POINT")
        flat_col = np.asarray(self.cols, dtype=np.float32).reshape(-1)
        col_attr.data.foreach_set("color", flat_col)

        # Smooth shading across every organ!
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
        mesh.update()

        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        if material is not None:
            obj.data.materials.append(material)
        return obj


def add_grooved_rmf_tube(
    mb: MeshBuilder,
    pts: np.ndarray,
    radii: np.ndarray,
    col_base: tuple[float, float, float],
    col_tip: tuple[float, float, float],
    sides: int = 8,
    groove_depth: float = 0.24,
    init_up: np.ndarray | None = None,
):
    """Add a closed, capped, RMF-swept stem/rachis/costa with authentic adaxial U-groove."""
    pts = np.asarray(pts, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = len(pts)
    T, R, S = compute_rmf(pts, init_up=init_up)

    verts, uvs, cols, faces = [], [], [], []
    # Cross-section angles: angle 0 is along +R (adaxial top, where U-groove sits!)
    angs = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    for i in range(n):
        v_coord = i / max(n - 1, 1)
        r = float(radii[i])
        c = tuple(col_base[k] * (1.0 - v_coord) + col_tip[k] * v_coord for k in range(3)) + (v_coord,)
        for k, a in enumerate(angs):
            # Adaxial groove indentation near a=0 (top surface of fern rachis!)
            groove = 1.0 - groove_depth * math.exp(-((math.sin(a * 0.5) / 0.28) ** 2))
            # Slightly wider horizontally than vertically
            rad_r = r * 0.92 * groove
            rad_s = r * 1.08
            pos = pts[i] + R[i] * (rad_r * math.cos(a)) + S[i] * (rad_s * math.sin(a))
            verts.append(pos)
            uvs.append((k / sides, v_coord * 6.0))
            cols.append(c)

    for i in range(n - 1):
        for k in range(sides):
            a0 = i * sides + k
            a1 = i * sides + (k + 1) % sides
            b0 = (i + 1) * sides + k
            b1 = (i + 1) * sides + (k + 1) % sides
            faces.append((a0, a1, b1, b0))

    # CLOSED CAPS at BOTH base and tip (ZERO hollow open pipes ever!)
    base_center_idx = len(verts)
    verts.append(pts[0] - T[0] * radii[0] * 0.4)
    uvs.append((0.5, 0.0))
    cols.append(col_base + (0.0,))
    for k in range(sides):
        faces.append((base_center_idx, (k + 1) % sides, k))

    tip_center_idx = len(verts)
    verts.append(pts[-1] + T[-1] * max(radii[-1] * 1.2, 0.0004))
    uvs.append((0.5, 6.0))
    cols.append(col_tip + (1.0,))
    last_ring = (n - 1) * sides
    for k in range(sides):
        faces.append((tip_center_idx, last_ring + k, last_ring + (k + 1) % sides))

    mb.add_chunk(verts, faces, uvs, cols)


def add_ramenta_scale(
    mb: MeshBuilder,
    origin: np.ndarray,
    tangent: np.ndarray,
    normal: np.ndarray,
    length: float,
    width: float,
    curl: float,
    rng_local: np.random.Generator,
):
    """Add a realistic 3D papery, curled, bicolored lanceolate ramenta scale on the stipe/rachis.

    Modeled directly after audited Scottish Dryopteris dilatata photo dd_val_13_p0:
    dark blackish-brown central midstripe with translucent pale papery tan margins!
    """
    t = tangent / max(np.linalg.norm(tangent), 1e-9)
    n = normal - np.dot(normal, t) * t
    n /= max(np.linalg.norm(n), 1e-9)
    b = np.cross(t, n)

    # Scale drapes organically along the stem (8°–34° soft spreading/curling, NOT rigid cactus spikes!)
    lift_ang = math.radians(rng_local.uniform(8.0, 34.0))
    yaw = rng_local.uniform(-0.75, 0.75)
    axis = math.cos(lift_ang) * t + math.sin(lift_ang) * (math.cos(yaw) * n + math.sin(yaw) * b)
    axis /= max(np.linalg.norm(axis), 1e-9)
    side = np.cross(axis, n)
    if np.linalg.norm(side) < 1e-6:
        side = b
    else:
        side /= np.linalg.norm(side)
    up = np.cross(side, axis)

    # 7 longitudinal stations x 3 across with papery ruffled edge crinkle (matching dd_val_13_p0!)
    K = 7
    verts, uvs, cols, faces = [], [], [], []
    c_center = (0.042, 0.022, 0.013, 1.0)
    c_rim = (0.46, 0.36, 0.23, 1.0)
    twist = rng_local.uniform(-0.85, 0.85)
    crinkle_ph = rng_local.uniform(0.0, 6.28)

    for i in range(K):
        s = i / (K - 1)
        w = width * math.sin(math.pi * min(0.99, 0.22 + 0.78 * s)) * ((1.0 - s) ** 0.65 + 0.02)
        bend = curl * length * (s ** 1.75) + 0.06 * length * math.sin(4.5 * s + crinkle_ph) * s
        pos_c = origin + axis * (s * length) + up * bend
        tw = twist * s
        sd = side * math.cos(tw) + up * math.sin(tw)
        up_l = -side * math.sin(tw) + up * math.cos(tw)
        ruf_l = up_l * (0.28 * w * math.sin(9.0 * s + crinkle_ph))
        ruf_r = up_l * (0.28 * w * math.cos(8.0 * s + crinkle_ph))
        verts.append(pos_c - sd * w * 0.5 + ruf_l)
        verts.append(pos_c)
        verts.append(pos_c + sd * w * 0.5 + ruf_r)
        uvs.extend([(0.0, s), (0.5, s), (1.0, s)])
        c_mid = tuple(c_center[k] * (1.0 - 0.32 * s) + c_rim[k] * (0.32 * s) for k in range(3)) + (s,)
        cols.extend([c_rim, c_mid, c_rim])

    for i in range(K - 1):
        r0 = 3 * i
        r1 = 3 * (i + 1)
        faces.append((r0, r0 + 1, r1 + 1, r1))
        faces.append((r0 + 1, r0 + 2, r1 + 2, r1 + 1))
    mb.add_chunk(verts, faces, uvs, cols)


def add_deformed_pinnule(
    mb: MeshBuilder,
    origin: np.ndarray,
    axis: np.ndarray,
    side: np.ndarray,
    up: np.ndarray,
    length: float,
    width_scale: float,
    arch_meta: dict,
    tint_rgb: tuple[float, float, float],
    age_val: float,
    rng_local: np.random.Generator,
):
    """Build an adaptive contoured, subdivided 3D pinnule shell with differential-growth buckling & exact UVs.

    Zero rectangular cards, zero 3-vertex combs:
      - Tightly follows `width_left` / `width_right` contour from atlas_meta.json
      - 14 longitudinal x 7 transverse vertices = 98 verts / 156 tris per pinnule
      - Unique per-instance revolute margin cupping, differential-growth edge undulation,
        longitudinal gravity arch, local torsion, and lateral falcate camber!
    """
    nu = int(CFG["pinnule_grid_u"])  # odd >= 5 so middle column sits right on costule!
    nv = int(CFG["pinnule_grid_v"])
    u0, v0, u1, v1 = arch_meta["uv_rect"]
    wl_arr = np.asarray(arch_meta["width_left"], dtype=np.float64)
    wr_arr = np.asarray(arch_meta["width_right"], dtype=np.float64)
    st_grid = np.linspace(0.0, 1.0, len(wl_arr))

    # Per-instance biological manifold warp: coherent graceful blade sheet when coherent_blade=True!
    if bool(CFG.get("coherent_blade", True)):
        droop = rng_local.uniform(0.025, 0.095) * (1.0 + 0.55 * age_val)
        falcate = rng_local.uniform(-0.07, 0.11)
        s_bend = rng_local.uniform(-0.04, 0.04)
        scale_l = rng_local.uniform(0.84, 1.16)
        scale_r = rng_local.uniform(0.84, 1.16)
        cup_str = CFG["revolute_cup"] * rng_local.uniform(0.65, 1.35)
        buckle_amp = CFG["edge_buckle_amp"] * rng_local.uniform(0.55, 1.35)
        buckle_freq = CFG["edge_buckle_freq"] * rng_local.uniform(0.80, 1.25)
        buckle_phase_l = rng_local.uniform(0.0, 2.0 * math.pi)
        buckle_phase_r = rng_local.uniform(0.0, 2.0 * math.pi)
        torsion = CFG["pinnule_torsion"] * rng_local.uniform(-1.1, 1.1)
        tip_curl = rng_local.uniform(-0.06, 0.08)
    else:
        droop = rng_local.uniform(0.06, 0.28) * (1.0 + 0.65 * age_val)
        falcate = rng_local.uniform(-0.14, 0.18)
        s_bend = rng_local.uniform(-0.08, 0.08)
        scale_l = rng_local.uniform(0.76, 1.24)
        scale_r = rng_local.uniform(0.76, 1.24)
        cup_str = CFG["revolute_cup"] * rng_local.uniform(0.55, 1.55)
        buckle_amp = CFG["edge_buckle_amp"] * rng_local.uniform(0.50, 1.65)
        buckle_freq = CFG["edge_buckle_freq"] * rng_local.uniform(0.72, 1.42)
        buckle_phase_l = rng_local.uniform(0.0, 2.0 * math.pi)
        buckle_phase_r = rng_local.uniform(0.0, 2.0 * math.pi)
        torsion = CFG["pinnule_torsion"] * rng_local.uniform(-1.6, 1.6)
        tip_curl = rng_local.uniform(-0.14, 0.16)

    vs = np.linspace(0.03, 0.96, nv)
    us_norm = np.linspace(-1.0, 1.0, nu)  # -1 = left margin, 0 = costule, +1 = right margin

    verts, uvs, cols, faces = [], [], [], []
    for iv, v_loc in enumerate(vs):
        xl = float(np.interp(v_loc, st_grid, wl_arr))
        xr = float(np.interp(v_loc, st_grid, wr_arr))
        if xr - xl < 0.03:
            mid = 0.5 * (xl + xr)
            xl, xr = mid - 0.015, mid + 0.015

        s = (v_loc - 0.03) / 0.93
        z_arch = -droop * length * (s ** 1.75) + tip_curl * length * (s ** 3.0)
        lat_sweep = (falcate * (s ** 1.8) + s_bend * math.sin(math.pi * s)) * length
        spine_pos = origin + axis * (s * length) + side * lat_sweep + up * z_arch

        tw = torsion * (s ** 1.1)
        sd_loc = side * math.cos(tw) + up * math.sin(tw)
        up_loc = -side * math.sin(tw) + up * math.cos(tw)

        for iu, u_n in enumerate(us_norm):
            u_tile = 0.5 * (xl + xr) + 0.5 * u_n * (xr - xl)
            # Independent left/right organic width asymmetry!
            asym_w = scale_l if u_n < 0 else scale_r
            x_phys = (u_tile - 0.5) * length * width_scale * asym_w
            edge_r = abs(u_n)

            # Revolute downward margin curl + quilted convex pillowing + hyperbolic differential-growth edge wave!
            # Real Dryopteris dilatata margins roll slightly downward while mid-lobe swells upward
            z_cup = -cup_str * (length * width_scale * 0.28) * (edge_r ** 1.85) + 0.025 * (length * width_scale) * math.sin(math.pi * edge_r)
            ph = buckle_phase_l if u_n < 0 else buckle_phase_r
            z_buckle = buckle_amp * (length * width_scale * 0.22) * (edge_r ** 1.55) * math.sin(2.0 * math.pi * buckle_freq * s + ph)

            # Exact Atlas UV coordinate
            u_atlas = u0 + u_tile * (u1 - u0)
            v_atlas = v0 + v_loc * (v1 - v0)

            # Direct 3D quilted lobe vertex displacement sampled from height_adaxial.png!
            z_quilt = 0.0
            if HEIGHT_ATLAS is not None:
                H_img, W_img = HEIGHT_ATLAS.shape
                px_u = int(np.clip(u_atlas * (W_img - 1), 0, W_img - 1))
                # Blender V=0 is image bottom (row H-1), V=1 is top (row 0)
                px_v = int(np.clip((1.0 - v_atlas) * (H_img - 1), 0, H_img - 1))
                z_quilt = (float(HEIGHT_ATLAS[px_v, px_u]) - 0.45) * float(CFG.get("vertex_quilt_disp", 0.0018)) * (length / 0.055)

            # Tuck base smoothly into costa so there is zero gap at attachment
            base_tuck = 1.0 - math.exp(-s / 0.06)
            pos = spine_pos + sd_loc * x_phys + up_loc * ((z_cup + z_buckle + z_quilt) * base_tuck)

            # Subtle per-vertex base-to-tip & crevice tint modulation
            ao = 0.84 + 0.16 * min(1.0, s * 2.5)
            verts.append(pos)
            uvs.append((u_atlas, v_atlas))
            cols.append((tint_rgb[0] * ao, tint_rgb[1] * ao, tint_rgb[2] * ao, age_val))

    # CRITICAL FIX: Verify geometric face normal aligns with +up (adaxial TOP face = frontfacing,
    # abaxial UNDERSIDE + sori = backfacing!).
    flip_winding = False
    if nu >= 2 and nv >= 2:
        p00 = np.asarray(verts[0])
        p10 = np.asarray(verts[1])
        p01 = np.asarray(verts[nu])
        n_test = np.cross(p10 - p00, p01 - p00)
        if float(np.dot(n_test, up)) < 0.0:
            flip_winding = True

    for iv in range(nv - 1):
        for iu in range(nu - 1):
            a = iv * nu + iu
            b = a + 1
            c = (iv + 1) * nu + iu + 1
            d = (iv + 1) * nu + iu
            faces.append((a, d, c, b) if flip_winding else (a, b, c, d))

    mb.add_chunk(verts, faces, uvs, cols)


def build_crozier(stem_mb: MeshBuilder, ram_mb: MeshBuilder, base: np.ndarray, azim: float, height: float, rng_local: np.random.Generator):
    """Build a coiled young fiddlehead (crozier) emerging from the crown center, clad in golden-brown ramenta."""
    n = 36
    pts = []
    radii = []
    # Vertical stem rising into an authentic logarithmic Archimedean spiral coil!
    dx, dy = math.cos(azim), math.sin(azim)
    for i in range(n):
        s = i / (n - 1)
        if s < 0.55:
            t = s / 0.55
            p = base + np.array([dx * 0.015 * t, dy * 0.015 * t, height * t])
        else:
            t = (s - 0.55) / 0.45
            theta = t * 2.65 * math.pi
            r_sp = 0.024 * math.exp(-0.55 * t)
            cx = base[0] + dx * (0.015 + 0.024)
            cy = base[1] + dy * (0.015 + 0.024)
            cz = base[2] + height
            p = np.array([
                cx - dx * r_sp * math.cos(theta),
                cy - dy * r_sp * math.cos(theta),
                cz + r_sp * math.sin(theta),
            ])
        pts.append(p)
        radii.append(0.0032 * (1.0 - 0.55 * s))
    pts = np.asarray(pts)
    radii = np.asarray(radii)
    add_grooved_rmf_tube(
        stem_mb, pts, radii,
        col_base=(0.24, 0.30, 0.10), col_tip=(0.30, 0.40, 0.11),
        sides=7, groove_depth=0.15,
    )
    T, R, S = compute_rmf(pts)
    for k in range(36):
        idx = int(rng_local.integers(2, n - 2))
        ang = rng_local.uniform(0.0, 2.0 * math.pi)
        nrm = R[idx] * math.cos(ang) + S[idx] * math.sin(ang)
        add_ramenta_scale(
            ram_mb, pts[idx] + nrm * radii[idx] * 0.9, T[idx], nrm,
            length=rng_local.uniform(0.006, 0.013), width=rng_local.uniform(0.0018, 0.0035),
            curl=rng_local.uniform(0.15, 0.45), rng_local=rng_local,
        )


# ==============================================================================
# 3. Full Dryopteris dilatata Plant Assembly (Phototropic + Collision-Relaxed)
# ==============================================================================
def build_dryopteris_dilatata():
    leaf_mb = MeshBuilder("Dryopteris_Pinnules")
    stem_mb = MeshBuilder("Dryopteris_Stems")
    ram_mb = MeshBuilder("Dryopteris_Ramenta")
    rhiz_mb = MeshBuilder("Dryopteris_Rhizome")

    archs_by_role = {"basal": [], "medial": [], "apical": [], "dead": []}
    for a in ATLAS_META["archetypes"]:
        archs_by_role[a["role"]].append(a)

    # Buried fibrous peat rhizome crown densely carpeted in overlapping dark scales (ZERO exposed smooth sphere!)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.026, location=(0.0, 0.0, -0.020))
    rh_obj = bpy.context.active_object
    rh_obj.name = "Dryopteris_Rhizome_Crown"
    rh_obj.scale = (1.15, 1.10, 0.50)
    for v in rh_obj.data.vertices:
        bump_r = 0.28 * math.sin(v.co.x * 55.0) * math.cos(v.co.y * 48.0) + 0.18 * math.sin(v.co.z * 65.0)
        v.co *= (1.0 + bump_r)
    rh_obj.data.polygons.foreach_set("use_smooth", [True] * len(rh_obj.data.polygons))
    rh_mat = bpy.data.materials.new("Rhizome_Peat_Mat")
    rh_mat.use_nodes = True
    rbs = rh_mat.node_tree.nodes.get("Principled BSDF")
    if rbs:
        rbs.inputs["Base Color"].default_value = (0.032, 0.020, 0.011, 1.0)
        rbs.inputs["Roughness"].default_value = 0.96
    rh_obj.data.materials.append(rh_mat)
    # Carpet crown base in dense curled dark-brown ramenta scales so stipes emerge from authentic scaly duff!
    for _ in range(140):
        az_rh = rng.uniform(0.0, 2.0 * math.pi)
        rad_rh = rng.uniform(0.004, 0.048)
        orig_rh = np.array([rad_rh * math.cos(az_rh), rad_rh * math.sin(az_rh), -0.004 + 0.010 * math.cos(rad_rh * 30.0)])
        nrm_rh = np.array([math.cos(az_rh), math.sin(az_rh), 0.75])
        nrm_rh /= np.linalg.norm(nrm_rh)
        add_ramenta_scale(
            ram_mb, orig_rh, np.array([0.0, 0.0, 1.0]), nrm_rh,
            length=rng.uniform(0.010, 0.020), width=rng.uniform(0.003, 0.006),
            curl=rng.uniform(-0.3, 0.5), rng_local=rng,
        )

    # Build primary mature crown + well-separated distant companion crowns (NEVER colliding into the hero crown!)
    n_comp = int(CFG.get("companion_crowns", 0))
    crown_defs = [
        {"offset": np.array([0.0, 0.0, 0.0]), "n_live": int(CFG["n_live_fronds"]), "n_dead": int(CFG["n_dead_fronds"]), "scale": 1.0, "is_hero": True},
    ]
    comp_offsets = [
        (np.array([-0.62, 0.44, 0.0]), 5, 1, 0.72),
        (np.array([0.64, 0.38, -0.005]), 4, 1, 0.65),
        (np.array([-0.18, 0.78, 0.012]), 4, 1, 0.74),
    ]
    for ci in range(min(n_comp, len(comp_offsets))):
        off, nl, nd, sc = comp_offsets[ci]
        crown_defs.append({"offset": off, "n_live": nl, "n_dead": nd, "scale": sc, "is_hero": False})

    # Natural phototropic lean vector (Scottish ferns lean subtly toward the canopy light gap!)
    photo_lean = np.array([rng.uniform(-0.12, 0.16), rng.uniform(-0.16, 0.08), 0.0])

    golden_angle = 2.399963229728653
    hero_macro_target = None

    for cdef in crown_defs:
        crown_off = cdef["offset"]
        n_live = cdef["n_live"]
        n_dead = cdef["n_dead"]
        c_scale = cdef["scale"]
        is_hero_crown = cdef["is_hero"]
        total_fronds = n_live + n_dead

        # Pre-plan frond azimuths & relax close azimuth pairs
        frond_specs = []
        az_offset = rng.uniform(0.0, 2.0 * math.pi) if not is_hero_crown else 0.0
        for fi in range(total_fronds):
            is_dead = fi >= n_live
            az = (az_offset + fi * golden_angle + rng.uniform(-0.34, 0.34)) % (2.0 * math.pi)
            # Inner fronds are younger, steeper, slightly brighter; outer fronds arch lower & broader!
            tier = (fi / max(n_live - 1, 1)) if not is_dead else 1.0
            L = CFG["frond_len_mean"] * c_scale * (0.64 + 0.50 * tier) * rng.uniform(0.84, 1.16)
            if is_dead:
                L *= rng.uniform(0.82, 1.05)
                elev0 = rng.uniform(0.24, 0.46)
                arch = rng.uniform(0.85, 1.18)
            else:
                elev0 = 1.24 - 0.54 * tier + rng.uniform(-0.12, 0.12)
                arch = 0.80 + 0.40 * tier + rng.uniform(-0.12, 0.12)
            frond_specs.append(dict(fi=fi, is_dead=is_dead, az=az, tier=tier, L=L, elev0=elev0, arch=arch))

        # Iterative angular repulsion among live fronds in similar elevation tiers (phototropic crown fan!)
        for _ in range(10):
            for i in range(n_live):
                for j in range(i + 1, n_live):
                    if abs(frond_specs[i]["tier"] - frond_specs[j]["tier"]) < 0.45:
                        daz = (frond_specs[j]["az"] - frond_specs[i]["az"] + math.pi) % (2.0 * math.pi) - math.pi
                        if abs(daz) < 0.40:
                            push = (0.40 - abs(daz)) * 0.22 * (1.0 if daz >= 0 else -1.0)
                            frond_specs[i]["az"] -= push
                            frond_specs[j]["az"] += push

        for sp in frond_specs:
            is_dead = sp["is_dead"]
            az = sp["az"]
            L = sp["L"]
            elev0 = sp["elev0"]
            arch = sp["arch"]
            tier = sp["tier"]

            # Stipe emerges from rhizome crown with organic slight sideways S-bend + phototropic lean
            base = crown_off + np.array([0.022 * math.cos(az), 0.022 * math.sin(az), 0.012 + 0.018 * (1.0 - tier)])
            n_r = 32
            seg = L / (n_r - 1)
            rach = [base.copy()]
            lat_wiggle = rng.uniform(-0.26, 0.26)
            wiggle_freq = rng.uniform(0.85, 1.45)
            for i in range(1, n_r):
                s = i / (n_r - 1)
                el = elev0 - arch * (s ** 1.38)
                az_s = az + lat_wiggle * math.sin(math.pi * wiggle_freq * s) * 0.45
                d = np.array([math.cos(el) * math.cos(az_s), math.cos(el) * math.sin(az_s), math.sin(el)]) + photo_lean * (s * 0.35)
                d /= max(np.linalg.norm(d), 1e-9)
                nxt = rach[-1] + d * seg
                if nxt[2] < 0.015:
                    nxt[2] = 0.015 + 0.008 * math.sin(s * 5.0)
                rach.append(nxt)
            rach = np.asarray(rach)
            s_rach = np.linspace(0.0, 1.0, n_r)

            # Authentic natural woodland sap-green stipe & rachis (NOT bright neon-lime sticks!)
            if is_dead:
                st_c0, st_c1 = (0.12, 0.062, 0.025), (0.18, 0.095, 0.038)
            else:
                st_c0, st_c1 = (0.12, 0.15, 0.055), (0.19, 0.28, 0.078)

            # Slender organically tapered rachis (stops well inside apical foliage — ZERO naked needles poking out!)
            rach_r = (0.0028 * (L / 0.72)) * ((1.0 - 0.94 * (s_rach ** 0.78)) + 0.03)
            add_grooved_rmf_tube(stem_mb, rach[:-3], rach_r[:-3], st_c0, st_c1, sides=8, groove_depth=0.28)

            T_r, R_r, S_r = compute_rmf(rach)
            if np.dot(R_r[n_r // 2], np.array([0.0, 0.0, 1.0])) < 0:
                R_r = -R_r
                S_r = -S_r

            # Dense bicolored ramenta scales along the bare stipe (s in 0.01..0.34), thinning along rachis!
            n_ram = int(CFG["ramenta_count_per_frond"] * (0.45 if is_dead else (1.0 if is_hero_crown else 0.45)))
            for _ in range(n_ram):
                u_s = float(rng.beta(1.1, 3.2)) * 0.85
                idx = min(n_r - 2, max(1, int(u_s * (n_r - 1))))
                frac = u_s * (n_r - 1) - idx
                pos_s = rach[idx] * (1.0 - frac) + rach[idx + 1] * frac
                r_s = rach_r[idx] * (1.0 - frac) + rach_r[idx + 1] * frac
                ang = rng.uniform(0.0, 2.0 * math.pi)
                nrm = R_r[idx] * math.cos(ang) + S_r[idx] * math.sin(ang)
                sc_len = rng.uniform(0.008, 0.018) * (1.0 - 0.62 * u_s)
                sc_wid = sc_len * rng.uniform(0.24, 0.38)
                add_ramenta_scale(
                    ram_mb, pos_s + nrm * r_s * 0.88, T_r[idx], nrm,
                    length=sc_len, width=sc_wid, curl=rng.uniform(-0.35, 0.45), rng_local=rng,
                )

            # Frond-level biological chlorophyll variation (younger inner fronds brighter; older outer slightly deeper/warmer)
            if is_dead:
                frond_tint = (rng.uniform(0.85, 1.10), rng.uniform(0.80, 1.05), rng.uniform(0.75, 1.0))
            else:
                hue_shift = rng.uniform(-0.11, 0.11) + 0.07 * tier
                frond_tint = (
                    float(np.clip(1.0 + hue_shift, 0.78, 1.24)),
                    float(np.clip(1.02 - 0.05 * tier + rng.uniform(-0.07, 0.08), 0.80, 1.20)),
                    float(np.clip(0.95 - 0.04 * tier + rng.uniform(-0.07, 0.06), 0.76, 1.12)),
                )

            stipe_frac = rng.uniform(0.22, 0.30)
            n_pinnae = int(CFG["pinna_pairs"]) if is_hero_crown else max(11, int(CFG["pinna_pairs"] * 0.82))
            miss_prob = float(CFG.get("pinnule_missing_prob", 0.035))

            for pi in range(n_pinnae):
                u_p = pi / max(n_pinnae - 1, 1)
                s_p = stipe_frac + (0.97 - stipe_frac) * (u_p ** 0.86)
                for pside in (-1.0, 1.0):
                    # Natural occasional weathered/shortened pinna in wild woodland!
                    if (not is_hero_crown or pi > 5) and rng.random() < 0.025:
                        continue
                    s_loc = float(np.clip(s_p + (0.0 if pside < 0 else rng.uniform(0.006, 0.018) * (1.0 - 0.4 * u_p)), stipe_frac, 0.985))
                    fidx = s_loc * (n_r - 1)
                    i0 = min(n_r - 2, int(fidx))
                    frac = fidx - i0
                    p_orig = rach[i0] * (1.0 - frac) + rach[i0 + 1] * frac
                    t_loc = T_r[i0] * (1.0 - frac) + T_r[i0 + 1] * frac
                    r_loc = R_r[i0] * (1.0 - frac) + R_r[i0 + 1] * frac
                    s_vec = S_r[i0] * (1.0 - frac) + S_r[i0 + 1] * frac
                    t_loc /= max(np.linalg.norm(t_loc), 1e-9)
                    r_loc /= max(np.linalg.norm(r_loc), 1e-9)
                    s_vec /= max(np.linalg.norm(s_vec), 1e-9)

                    blade_env = ((1.0 - u_p) ** 0.78) * (0.78 + 0.30 * math.sin(math.pi * min(1.0, u_p * 1.4 + 0.18)))
                    pinna_len = L * 0.33 * blade_env * rng.uniform(0.86, 1.14)
                    if pinna_len < 0.022:
                        continue

                    fwd = math.radians(72.0 - 22.0 * u_p + rng.uniform(-5.0, 5.0))
                    dihed = math.radians(rng.uniform(2.0, 10.0) if bool(CFG.get("coherent_blade", True)) else rng.uniform(2.0, 18.0) * (1.0 - 0.4 * tier))
                    p_dir = (
                        math.cos(fwd) * t_loc
                        + pside * math.sin(fwd) * math.cos(dihed) * s_vec
                        + math.sin(dihed) * r_loc
                    )
                    p_dir /= max(np.linalg.norm(p_dir), 1e-9)

                    n_c = 12 if pinna_len > 0.08 else 7
                    costa = [p_orig.copy()]
                    c_seg = pinna_len / (n_c - 1)
                    if bool(CFG.get("coherent_blade", True)):
                        c_droop = rng.uniform(0.08, 0.20) * (1.0 + 0.3 * tier)
                        c_falc = rng.uniform(0.06, 0.18)
                        c_wave = rng.uniform(-0.04, 0.04)
                    else:
                        c_droop = rng.uniform(0.16, 0.42) * (1.0 + 0.4 * tier)
                        c_falc = rng.uniform(0.06, 0.28)
                        c_wave = rng.uniform(-0.08, 0.08)
                    for ci in range(1, n_c):
                        cs = ci / (n_c - 1)
                        cd = p_dir + t_loc * (c_falc * cs + c_wave * math.sin(math.pi * cs)) - np.array([0.0, 0.0, c_droop * (cs ** 1.4)])
                        cd /= max(np.linalg.norm(cd), 1e-9)
                        costa.append(costa[-1] + cd * c_seg)
                    costa = np.asarray(costa)
                    cs_arr = np.linspace(0.0, 1.0, n_c)
                    costa_draw_n = max(3, n_c - 2)
                    c_rad = (0.00145 * float(CFG.get("costa_rad_scale", 0.42)) * (pinna_len / 0.22) ** 0.65) * (1.0 - 0.84 * cs_arr) + 0.00011
                    add_grooved_rmf_tube(stem_mb, costa[:costa_draw_n], c_rad[:costa_draw_n], st_c1, st_c1, sides=6, groove_depth=0.18, init_up=r_loc)

                    # Track the HIGHEST unobstructed mid-pinna on the hero crown so ZERO frond ever blocks our macro lenses!
                    if is_hero_crown and (not is_dead) and (1 <= pi <= 4) and pinna_len > 0.11:
                        cand_c = costa[n_c // 2].copy()
                        if hero_macro_target is None or cand_c[2] > hero_macro_target["center"][2]:
                            hero_macro_target = {
                                "center": cand_c,
                                "up": r_loc.copy(),
                                "tangent": p_dir.copy(),
                                "frond_dir": t_loc.copy(),
                                "pinna_len": pinna_len,
                            }

                    if is_hero_crown and (not is_dead) and pinna_len > 0.11:
                        Tc_r, Rc_r, Sc_r = compute_rmf(costa, init_up=r_loc)
                        for _ in range(rng.integers(3, 7)):
                            ci_r = int(rng.integers(1, max(2, n_c // 2)))
                            add_ramenta_scale(
                                ram_mb, costa[ci_r], Tc_r[ci_r], -Rc_r[ci_r],
                                length=rng.uniform(0.003, 0.006), width=rng.uniform(0.0009, 0.0016),
                                curl=rng.uniform(-0.2, 0.3), rng_local=rng,
                            )

                    Tc, Rc, Sc = compute_rmf(costa, init_up=r_loc)
                    if np.dot(Rc[n_c // 2], np.array([0.0, 0.0, 1.0])) < 0:
                        Rc = -Rc
                        Sc = -Sc

                    dens_sc = float(CFG.get("pinnule_density_scale", 0.72))
                    n_pinnules = max(4, int(round(13 * dens_sc * (pinna_len / 0.20) ** 0.75)))
                    for li in range(n_pinnules):
                        u_l = li / max(n_pinnules - 1, 1)
                        s_c = 0.05 + 0.84 * (u_l ** 0.88)
                        for lside in (-1.0, 1.0):
                            # Natural wild grazing/weathering gap (breaks mechanical perfection!)
                            if rng.random() < miss_prob:
                                continue
                            s_cl = float(np.clip(s_c + (0.0 if lside < 0 else 0.028 * (1.0 - 0.5 * u_l)) + rng.uniform(-0.012, 0.012), 0.04, 0.91))
                            fc = s_cl * (n_c - 1)
                            c0 = min(n_c - 2, int(fc))
                            cf = fc - c0
                            l_orig = costa[c0] * (1.0 - cf) + costa[c0 + 1] * cf
                            ct = Tc[c0] * (1.0 - cf) + Tc[c0 + 1] * cf
                            cr = Rc[c0] * (1.0 - cf) + Rc[c0 + 1] * cf
                            cs_v = Sc[c0] * (1.0 - cf) + Sc[c0 + 1] * cf
                            ct /= max(np.linalg.norm(ct), 1e-9)
                            cr /= max(np.linalg.norm(cr), 1e-9)
                            cs_v /= max(np.linalg.norm(cs_v), 1e-9)

                            l_out_test = lside * cs_v
                            is_basiscopic = float(np.dot(l_out_test, -t_loc)) > 0.0

                            asym_mult = 1.0
                            if u_p < 0.40 and u_l < 0.35 and is_basiscopic:
                                asym_mult = 1.0 + (CFG["basal_asym_boost"] - 1.0) * (1.0 - u_p / 0.40) * (1.0 - u_l / 0.35)

                            pinnule_env = ((1.0 - u_l) ** 0.62) * (0.86 + 0.22 * math.sin(math.pi * min(1.0, 0.16 + u_l * 0.84)))
                            pinnule_len = pinna_len * float(CFG.get("pinnule_len_frac", 0.25)) * pinnule_env * asym_mult * rng.uniform(0.88, 1.12)
                            if pinnule_len < 0.0085:
                                continue

                            if bool(CFG.get("coherent_blade", True)):
                                lfwd = math.radians(74.0 - 20.0 * u_l + rng.uniform(-5.0, 5.0))
                                lpitch = math.radians(rng.uniform(-4.0, 5.0))
                            else:
                                lfwd = math.radians(64.0 - 18.0 * u_l + rng.uniform(-10.0, 10.0))
                                lpitch = math.radians(rng.uniform(-12.0, 16.0))
                            l_axis = (
                                math.cos(lfwd) * ct
                                + lside * math.sin(lfwd) * cs_v
                                + math.sin(lpitch) * cr
                            )
                            l_axis /= max(np.linalg.norm(l_axis), 1e-9)
                            l_side = np.cross(cr, l_axis)
                            l_side /= max(np.linalg.norm(l_side), 1e-9)
                            l_up = np.cross(l_axis, l_side)
                            l_up /= max(np.linalg.norm(l_up), 1e-9)
                            if np.dot(l_up, cr) < 0:
                                l_up = -l_up
                                l_side = -l_side

                            if is_dead:
                                pool = archs_by_role["dead"]
                            elif u_l > 0.68 or u_p > 0.72:
                                pool = archs_by_role["apical"]
                            elif (u_p < 0.35 and u_l < 0.35) or asym_mult > 1.2:
                                pool = archs_by_role["basal"]
                            else:
                                pool = archs_by_role["medial"]
                            arch_meta = pool[int(rng.integers(0, len(pool)))]

                            p_tint = (
                                frond_tint[0] * rng.uniform(0.90, 1.10),
                                frond_tint[1] * rng.uniform(0.91, 1.09),
                                frond_tint[2] * rng.uniform(0.89, 1.11),
                            )
                            age_v = 0.95 if is_dead else float(np.clip(0.15 + 0.55 * tier + 0.15 * (1.0 - u_p) + rng.uniform(-0.1, 0.1), 0.05, 0.85))
                            w_scale = rng.uniform(0.88, 1.20) * float(CFG.get("pinnule_width_mult", 1.28)) * (1.02 if arch_meta["role"] == "basal" else 0.92)

                            add_deformed_pinnule(
                                leaf_mb,
                                origin=l_orig - l_axis * (pinnule_len * 0.07),
                                axis=l_axis,
                                side=l_side,
                                up=l_up,
                                length=pinnule_len,
                                width_scale=w_scale,
                                arch_meta=arch_meta,
                                tint_rgb=p_tint,
                                age_val=age_v,
                                rng_local=rng,
                            )

                    tip_len = pinna_len * 0.24 * rng.uniform(0.88, 1.15)
                    if tip_len >= 0.008:
                        pool_ap = archs_by_role["dead"] if is_dead else archs_by_role["apical"]
                        arch_ap = pool_ap[int(rng.integers(0, len(pool_ap)))]
                        add_deformed_pinnule(
                            leaf_mb,
                            origin=costa[-2] - Tc[-2] * (tip_len * 0.18),
                            axis=Tc[-2],
                            side=Sc[-2],
                            up=Rc[-2],
                            length=tip_len,
                            width_scale=0.95 * float(CFG.get("pinnule_width_mult", 1.28)),
                            arch_meta=arch_ap,
                            tint_rgb=frond_tint,
                            age_val=0.95 if is_dead else 0.25,
                            rng_local=rng,
                        )

            frond_tip_len = L * 0.11
            pool_ap = archs_by_role["dead"] if is_dead else archs_by_role["apical"]
            add_deformed_pinnule(
                leaf_mb,
                origin=rach[-2] - T_r[-2] * (frond_tip_len * 0.22),
                axis=T_r[-2],
                side=S_r[-2],
                up=R_r[-2],
                length=frond_tip_len,
                width_scale=0.92 * float(CFG.get("pinnule_width_mult", 1.28)),
                arch_meta=pool_ap[int(rng.integers(0, len(pool_ap)))],
                tint_rgb=frond_tint,
                age_val=0.95 if is_dead else 0.20,
                rng_local=rng,
            )

    # Central coiled young fiddlehead croziers
    for ci in range(int(CFG["n_croziers"])):
        az_c = rng.uniform(0.0, 2.0 * math.pi)
        build_crozier(
            stem_mb, ram_mb,
            base=np.array([0.012 * math.cos(az_c), 0.012 * math.sin(az_c), 0.02]),
            azim=az_c, height=rng.uniform(0.11, 0.19), rng_local=rng,
        )

    return leaf_mb, stem_mb, ram_mb, rhiz_mb, hero_macro_target


# ==============================================================================
# 4. OpenPBR Two-Sided Foliage Materials + Grounded Scottish Woodland Floor
# ==============================================================================
def load_img(name: str, colorspace: str = "sRGB"):
    im = bpy.data.images.load(str(ATLAS_DIR / name), check_existing=True)
    im.colorspace_settings.name = colorspace
    return im


def make_pinnule_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Dryopteris_Pinnule_OpenPBR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    geom = nt.nodes.new("ShaderNodeNewGeometry")  # Backfacing switches Adaxial (top) vs Abaxial (underside+sori)!
    uv = nt.nodes.new("ShaderNodeTexCoord")
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.attribute_name = "TintAge"

    # Load all 8 registered 4K PBR maps
    def tex_node(fname, cs, loc):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = load_img(fname, cs)
        n.extension = "CLIP"
        n.location = loc
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
        return n

    t_alb_top = tex_node("albedo_adaxial.png", "sRGB", (-900, 400))
    t_alb_bot = tex_node("albedo_abaxial.png", "sRGB", (-900, 150))
    t_nrm_top = tex_node("normal_adaxial.png", "Non-Color", (-900, -120))
    t_nrm_bot = tex_node("normal_abaxial.png", "Non-Color", (-900, -370))
    t_rgh_top = tex_node("roughness_adaxial.png", "Non-Color", (-900, -620))
    t_rgh_bot = tex_node("roughness_abaxial.png", "Non-Color", (-900, -840))
    t_thick = tex_node("thickness.png", "Non-Color", (-900, -1060))
    t_alpha = tex_node("alpha.png", "Non-Color", (-900, -1280))

    # Mix Adaxial / Abaxial by Backfacing
    mix_alb = nt.nodes.new("ShaderNodeMix")
    mix_alb.data_type = "RGBA"
    nt.links.new(geom.outputs["Backfacing"], mix_alb.inputs["Factor"])
    nt.links.new(t_alb_top.outputs["Color"], mix_alb.inputs["A"])
    nt.links.new(t_alb_bot.outputs["Color"], mix_alb.inputs["B"])

    # Multiply by per-instance biological tint & crevice AO from vertex color + fresh woodland albedo lift
    mul_tint = nt.nodes.new("ShaderNodeMix")
    mul_tint.data_type = "RGBA"
    mul_tint.blend_type = "MULTIPLY"
    mul_tint.inputs["Factor"].default_value = 1.0
    nt.links.new(mix_alb.outputs["Result"], mul_tint.inputs["A"])
    nt.links.new(vcol.outputs["Color"], mul_tint.inputs["B"])

    albedo_lift_node = nt.nodes.new("ShaderNodeHueSaturation")
    albedo_lift_node.inputs["Value"].default_value = float(CFG.get("albedo_lift", 1.24))
    albedo_lift_node.inputs["Saturation"].default_value = 0.96
    nt.links.new(mul_tint.outputs["Result"], albedo_lift_node.inputs["Color"])

    # CONTINUOUS 3D WORLD-SPACE BIOLOGICAL PATINA (breaks pinnule-to-pinnule color/aging/wetness stamping!)
    patina_str = float(CFG.get("world_patina_strength", 0.42))
    n_world_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_world_macro.inputs["Scale"].default_value = 2.8
    n_world_macro.inputs["Detail"].default_value = 7.0
    n_world_macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(uv.outputs["Object"], n_world_macro.inputs["Vector"])

    n_world_fleck = nt.nodes.new("ShaderNodeTexNoise")
    n_world_fleck.inputs["Scale"].default_value = 13.5
    n_world_fleck.inputs["Detail"].default_value = 8.0
    n_world_fleck.inputs["Roughness"].default_value = 0.70
    nt.links.new(uv.outputs["Object"], n_world_fleck.inputs["Vector"])

    # Continuous spatial chlorophyll shift: cool shaded woodland green <-> sunlit yellow-olive <-> subtle russet tip flecks
    pat_ramp = nt.nodes.new("ShaderNodeValToRGB")
    pat_ramp.color_ramp.elements[0].position = 0.22
    pat_ramp.color_ramp.elements[0].color = (0.76, 0.88, 0.72, 1.0)
    e_pm = pat_ramp.color_ramp.elements.new(0.55)
    e_pm.color = (1.02, 1.04, 0.95, 1.0)
    pat_ramp.color_ramp.elements[1].position = 0.84
    pat_ramp.color_ramp.elements[1].color = (1.22, 1.08, 0.62, 1.0)
    nt.links.new(n_world_macro.outputs["Fac"], pat_ramp.inputs["Fac"])

    albedo_patina = nt.nodes.new("ShaderNodeMix")
    albedo_patina.data_type = "RGBA"
    albedo_patina.blend_type = "MULTIPLY"
    albedo_patina.inputs["Factor"].default_value = patina_str
    nt.links.new(albedo_lift_node.outputs["Color"], albedo_patina.inputs["A"])
    nt.links.new(pat_ramp.outputs["Color"], albedo_patina.inputs["B"])

    # Subtle localized world-space russet/sun-scorch fleck patches (only where high-freq noise > 0.78!)
    fleck_ramp = nt.nodes.new("ShaderNodeValToRGB")
    fleck_ramp.color_ramp.elements[0].position = 0.74
    fleck_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    fleck_ramp.color_ramp.elements[1].position = 0.90
    fleck_ramp.color_ramp.elements[1].color = (0.55 * patina_str, 0.55 * patina_str, 0.55 * patina_str, 1.0)
    nt.links.new(n_world_fleck.outputs["Fac"], fleck_ramp.inputs["Fac"])

    albedo_final = nt.nodes.new("ShaderNodeMix")
    albedo_final.data_type = "RGBA"
    albedo_final.blend_type = "MIX"
    albedo_final.inputs["B"].default_value = (0.14, 0.095, 0.032, 1.0)  # natural autumn bronze fleck
    nt.links.new(fleck_ramp.outputs["Color"], albedo_final.inputs["Factor"])
    nt.links.new(albedo_patina.outputs["Result"], albedo_final.inputs["A"])

    # Natural satin-waxy adaxial roughness + continuous world-space dampness variation!
    rgh_var = nt.nodes.new("ShaderNodeMapRange")
    rgh_var.inputs["From Min"].default_value = 0.25
    rgh_var.inputs["From Max"].default_value = 0.78
    rgh_var.inputs["To Min"].default_value = float(CFG.get("adaxial_roughness_add", 0.22)) - 0.10
    rgh_var.inputs["To Max"].default_value = float(CFG.get("adaxial_roughness_add", 0.22)) + 0.14
    nt.links.new(n_world_fleck.outputs["Fac"], rgh_var.inputs["Value"])

    rgh_top_lift = nt.nodes.new("ShaderNodeMath")
    rgh_top_lift.operation = "ADD"
    rgh_top_lift.use_clamp = True
    nt.links.new(t_rgh_top.outputs["Color"], rgh_top_lift.inputs[0])
    nt.links.new(rgh_var.outputs["Result"], rgh_top_lift.inputs[1])

    mix_rgh = nt.nodes.new("ShaderNodeMix")
    mix_rgh.data_type = "FLOAT"
    nt.links.new(geom.outputs["Backfacing"], mix_rgh.inputs["Factor"])
    nt.links.new(rgh_top_lift.outputs["Value"], mix_rgh.inputs["A"])
    nt.links.new(t_rgh_bot.outputs["Color"], mix_rgh.inputs["B"])

    # Gentle realistic biological quilted normal strength (zero exaggerated rubber grooves!)
    nm_top = nt.nodes.new("ShaderNodeNormalMap")
    nm_top.inputs["Strength"].default_value = float(CFG.get("normal_strength_top", 0.58))
    nt.links.new(t_nrm_top.outputs["Color"], nm_top.inputs["Color"])

    nm_bot = nt.nodes.new("ShaderNodeNormalMap")
    nm_bot.inputs["Strength"].default_value = float(CFG.get("normal_strength_bot", 0.85))
    nt.links.new(t_nrm_bot.outputs["Color"], nm_bot.inputs["Color"])

    mix_nrm = nt.nodes.new("ShaderNodeMix")
    mix_nrm.data_type = "VECTOR"
    nt.links.new(geom.outputs["Backfacing"], mix_nrm.inputs["Factor"])
    nt.links.new(nm_top.outputs["Normal"], mix_nrm.inputs["A"])
    nt.links.new(nm_bot.outputs["Normal"], mix_nrm.inputs["B"])

    # Subtle natural damp cuticle coat (roughness 0.28 — soft satin dew sheen, ZERO mirror sun blotches!)
    inv_back = nt.nodes.new("ShaderNodeMath")
    inv_back.operation = "SUBTRACT"
    inv_back.inputs[0].default_value = 1.0
    nt.links.new(geom.outputs["Backfacing"], inv_back.inputs[1])

    coat_w = nt.nodes.new("ShaderNodeMath")
    coat_w.operation = "MULTIPLY"
    coat_w.inputs[1].default_value = float(CFG["wetness"]) * 0.65
    nt.links.new(inv_back.outputs["Value"], coat_w.inputs[0])

    # Subtle grazing Charlie sheen on both faces (stronger on velvety abaxial underside!)
    sheen_mix = nt.nodes.new("ShaderNodeMix")
    sheen_mix.data_type = "FLOAT"
    sheen_mix.inputs["A"].default_value = 0.14
    sheen_mix.inputs["B"].default_value = 0.40
    nt.links.new(geom.outputs["Backfacing"], sheen_mix.inputs["Factor"])

    # OpenPBR Principled BSDF (reflective side)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.42
    bsdf.inputs["Specular IOR Level"].default_value = 0.34
    bsdf.inputs["Coat Roughness"].default_value = 0.28
    bsdf.inputs["Coat IOR"].default_value = 1.333
    bsdf.inputs["Sheen Roughness"].default_value = 0.68
    nt.links.new(albedo_final.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(mix_rgh.outputs["Result"], bsdf.inputs["Roughness"])
    nt.links.new(mix_nrm.outputs["Result"], bsdf.inputs["Normal"])
    nt.links.new(coat_w.outputs["Value"], bsdf.inputs["Coat Weight"])
    nt.links.new(sheen_mix.outputs["Result"], bsdf.inputs["Sheen Weight"])

    # Physically coupled Vascular Backlight Translucency:
    # trans_weight = (1 - thickness)^1.35 * translucency_strength -> veins cast internal shadows!
    inv_th = nt.nodes.new("ShaderNodeMath")
    inv_th.operation = "SUBTRACT"
    inv_th.inputs[0].default_value = 1.0
    nt.links.new(t_thick.outputs["Color"], inv_th.inputs[1])

    pow_th = nt.nodes.new("ShaderNodeMath")
    pow_th.operation = "POWER"
    pow_th.inputs[1].default_value = 1.35
    nt.links.new(inv_th.outputs["Value"], pow_th.inputs[0])

    tr_fac = nt.nodes.new("ShaderNodeMath")
    tr_fac.operation = "MULTIPLY"
    tr_fac.inputs[1].default_value = float(CFG["translucency_strength"])
    nt.links.new(pow_th.outputs["Value"], tr_fac.inputs[0])

    # Chlorophyll-shifted transmitted tint (brighter warm yellow-green through mesophyll!)
    trans_col = nt.nodes.new("ShaderNodeMix")
    trans_col.data_type = "RGBA"
    trans_col.blend_type = "MULTIPLY"
    trans_col.inputs["Factor"].default_value = 1.0
    trans_col.inputs["B"].default_value = (1.35, 1.48, 0.45, 1.0)
    nt.links.new(albedo_final.outputs["Result"], trans_col.inputs["A"])

    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(trans_col.outputs["Result"], transl.inputs["Color"])
    nt.links.new(mix_nrm.outputs["Result"], transl.inputs["Normal"])

    mix_tr = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tr_fac.outputs["Value"], mix_tr.inputs["Fac"])
    nt.links.new(bsdf.outputs["BSDF"], mix_tr.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix_tr.inputs[2])

    # Clean Alpha Cutout via Transparent BSDF (paired with 32 transparent bounces = ZERO black cards!)
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_alpha = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(t_alpha.outputs["Color"], mix_alpha.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_alpha.inputs[1])
    nt.links.new(mix_tr.outputs["Shader"], mix_alpha.inputs[2])

    nt.links.new(mix_alpha.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_stem_material() -> bpy.types.Material:
    mat = bpy.data.materials.new("Dryopteris_Stem_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.attribute_name = "TintAge"
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # Fine longitudinal fibrous micro-bump along stem
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (18.0, 2.0, 18.0)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 14.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.14
    bump.inputs["Distance"].default_value = 0.0005
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.36
    bsdf.inputs["Coat Weight"].default_value = float(CFG["wetness"]) * 0.45
    bsdf.inputs["Coat Roughness"].default_value = 0.10
    bsdf.inputs["Subsurface Weight"].default_value = 0.18
    bsdf.inputs["Subsurface Scale"].default_value = 0.004
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_ramenta_material() -> bpy.types.Material:
    """Papery translucent bicolored ramenta scales (dark center stripe, pale translucent papery rim!)."""
    mat = bpy.data.materials.new("Dryopteris_Ramenta_Mat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    vcol = nt.nodes.new("ShaderNodeAttribute")
    vcol.attribute_name = "TintAge"

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.58
    bsdf.inputs["Sheen Weight"].default_value = 0.30
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])

    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    nt.links.new(vcol.outputs["Color"], transl.inputs["Color"])

    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.32
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_woodland_floor():
    """Grounded photographic Scottish woodland floor using REAL CC0 2K PBR displaced forest leaf litter
    (`leaves_forest_ground` + `forest_leaves_03` + `mossy_rock`), mossy fallen deadwood log, weathered
    mossy slate boulders, and sparse natural woodland sedge/twigs — ZERO synthetic almond polygons!"""
    hab_dir = BOT_V2 / "habitat_cc0"
    p_lfg = hab_dir / "leaves_forest_ground"
    p_fl3 = hab_dir / "forest_leaves_03"
    p_mrk = hab_dir / "mossy_rock"
    use_cc0 = bool(CFG.get("use_cc0_habitat", True)) and (p_lfg / "albedo.jpg").exists() and (p_mrk / "albedo.jpg").exists()

    def load_pbr_img(path: Path, cs: str = "sRGB"):
        im = bpy.data.images.load(str(path), check_existing=True)
        im.colorspace_settings.name = cs
        return im

    def ground_h(x, y):
        r = math.hypot(x, y)
        return (
            0.042 * math.sin(x * 1.9 + 0.5) * math.cos(y * 1.7)
            + 0.018 * math.sin(x * 6.2 - y * 5.8)
            + 0.008 * math.sin(x * 18.0 + y * 15.0)
            - 0.020 * math.exp(-(r * r) / 0.16)
            - 0.016
        )

    subdiv = 220 if use_cc0 else 140
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=subdiv, y_subdivisions=subdiv, size=4.6, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "Scottish_Woodland_Floor"

    disp_arr = None
    if use_cc0 and (p_lfg / "disp.jpg").exists():
        from PIL import Image as _PILImage
        disp_arr = np.asarray(_PILImage.open(p_lfg / "disp.jpg").convert("L"), dtype=np.float32) / 255.0

    uv_tile_scale = 3.2  # ~1.4m physical tile across 4.6m floor -> crisp real oak/beech leaf scale!
    for v in ground.data.vertices:
        h = ground_h(v.co.x, v.co.y)
        if disp_arr is not None:
            u = ((v.co.x / 4.6 + 0.5) * uv_tile_scale) % 1.0
            w = ((v.co.y / 4.6 + 0.5) * uv_tile_scale) % 1.0
            H_d, W_d = disp_arr.shape
            dval = float(disp_arr[int(w * (H_d - 1)), int(u * (W_d - 1))]) - 0.5
            h += dval * 0.038
        v.co.z = h
    ground.data.polygons.foreach_set("use_smooth", [True] * len(ground.data.polygons))
    ground.data.update()

    if use_cc0:
        # Multi-layer anti-tiling REAL 2K CC0 woodland floor material (leaves_forest_ground + rotated forest_leaves_03 + mossy_rock!)
        mat = bpy.data.materials.new("Scottish_CC0_Woodland_Floor")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tc = nt.nodes.new("ShaderNodeTexCoord")

        def make_mapped_pbr(pdir: Path, scale: float, rot_z: float):
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (scale, scale, scale)
            mp.inputs["Rotation"].default_value = (0.0, 0.0, rot_z)
            nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

            t_a = nt.nodes.new("ShaderNodeTexImage")
            t_a.image = load_pbr_img(pdir / "albedo.jpg", "sRGB")
            nt.links.new(mp.outputs["Vector"], t_a.inputs["Vector"])

            t_n = nt.nodes.new("ShaderNodeTexImage")
            t_n.image = load_pbr_img(pdir / "normal.jpg", "Non-Color")
            nt.links.new(mp.outputs["Vector"], t_n.inputs["Vector"])

            t_r = nt.nodes.new("ShaderNodeTexImage")
            t_r.image = load_pbr_img(pdir / "roughness.jpg", "Non-Color")
            nt.links.new(mp.outputs["Vector"], t_r.inputs["Vector"])
            return t_a, t_n, t_r

        a1, n1, r1 = make_mapped_pbr(p_lfg, uv_tile_scale, 0.0)
        a2, n2, r2 = make_mapped_pbr(p_fl3 if (p_fl3 / "albedo.jpg").exists() else p_lfg, uv_tile_scale * 1.18, 1.37)
        a3, n3, r3 = make_mapped_pbr(p_mrk, uv_tile_scale * 0.92, 0.72)

        # World-space low-frequency noise masks to blend leaf litter A / leaf litter B / mossy patches with ZERO tiling!
        m_leaf = nt.nodes.new("ShaderNodeTexNoise")
        m_leaf.inputs["Scale"].default_value = 1.65
        m_leaf.inputs["Detail"].default_value = 6.0
        nt.links.new(tc.outputs["Object"], m_leaf.inputs["Vector"])

        m_moss = nt.nodes.new("ShaderNodeTexNoise")
        m_moss.inputs["Scale"].default_value = 2.3
        m_moss.inputs["Detail"].default_value = 7.0
        m_moss.inputs["Roughness"].default_value = 0.65
        nt.links.new(tc.outputs["Object"], m_moss.inputs["Vector"])

        moss_ramp = nt.nodes.new("ShaderNodeValToRGB")
        moss_ramp.color_ramp.elements[0].position = 0.48
        moss_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        moss_ramp.color_ramp.elements[1].position = 0.72
        moss_ramp.color_ramp.elements[1].color = (0.85, 0.85, 0.85, 1.0)
        nt.links.new(m_moss.outputs["Fac"], moss_ramp.inputs["Fac"])

        def blend2(dtype, fac_out, x_out, y_out):
            m = nt.nodes.new("ShaderNodeMix")
            m.data_type = dtype
            nt.links.new(fac_out, m.inputs["Factor"])
            nt.links.new(x_out, m.inputs["A"])
            nt.links.new(y_out, m.inputs["B"])
            return m

        alb_ab = blend2("RGBA", m_leaf.outputs["Fac"], a1.outputs["Color"], a2.outputs["Color"])
        alb_all = blend2("RGBA", moss_ramp.outputs["Color"], alb_ab.outputs["Result"], a3.outputs["Color"])
        # Slightly darken/enrich woodland duff so crisp bright-sage fern fronds pop like real Scottish woodland photos
        alb_hsv = nt.nodes.new("ShaderNodeHueSaturation")
        alb_hsv.inputs["Value"].default_value = float(CFG.get("floor_value_mult", 0.62))
        alb_hsv.inputs["Saturation"].default_value = 1.06
        nt.links.new(alb_all.outputs["Result"], alb_hsv.inputs["Color"])

        rgh_ab = blend2("FLOAT", m_leaf.outputs["Fac"], r1.outputs["Color"], r2.outputs["Color"])
        rgh_all = blend2("FLOAT", moss_ramp.outputs["Color"], rgh_ab.outputs["Result"], r3.outputs["Color"])

        nrm_ab = blend2("RGBA", m_leaf.outputs["Fac"], n1.outputs["Color"], n2.outputs["Color"])
        nrm_all = blend2("RGBA", moss_ramp.outputs["Color"], nrm_ab.outputs["Result"], n3.outputs["Color"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 1.15
        nt.links.new(nrm_all.outputs["Result"], nmap.inputs["Color"])

        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Specular IOR Level"].default_value = 0.28
        nt.links.new(alb_hsv.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(rgh_all.outputs["Result"], bsdf.inputs["Roughness"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        ground.data.materials.append(mat)

        # REAL 2K CC0 Mossy Rock PBR (box-mapped so ZERO UV stretching on boulders & mossy fallen log!)
        rock_mat = bpy.data.materials.new("Scottish_CC0_Mossy_Rock")
        rock_mat.use_nodes = True
        rnt = rock_mat.node_tree
        rnt.nodes.clear()
        ro = rnt.nodes.new("ShaderNodeOutputMaterial")
        rtc = rnt.nodes.new("ShaderNodeTexCoord")
        rmp = rnt.nodes.new("ShaderNodeMapping")
        rmp.inputs["Scale"].default_value = (1.8, 1.8, 1.8)
        rnt.links.new(rtc.outputs["Object"], rmp.inputs["Vector"])

        def box_tex(fname, cs):
            t = rnt.nodes.new("ShaderNodeTexImage")
            t.image = load_pbr_img(p_mrk / fname, cs)
            t.projection = "BOX"
            t.projection_blend = 0.25
            rnt.links.new(rmp.outputs["Vector"], t.inputs["Vector"])
            return t

        ra = box_tex("albedo.jpg", "sRGB")
        rr = box_tex("roughness.jpg", "Non-Color")
        rd = box_tex("disp.jpg", "Non-Color")
        rb = rnt.nodes.new("ShaderNodeBump")
        rb.inputs["Strength"].default_value = 0.90
        rb.inputs["Distance"].default_value = 0.025
        rnt.links.new(rd.outputs["Color"], rb.inputs["Height"])
        rbsdf = rnt.nodes.new("ShaderNodeBsdfPrincipled")
        rbsdf.inputs["Specular IOR Level"].default_value = 0.24
        rnt.links.new(ra.outputs["Color"], rbsdf.inputs["Base Color"])
        rnt.links.new(rr.outputs["Color"], rbsdf.inputs["Roughness"])
        rnt.links.new(rb.outputs["Normal"], rbsdf.inputs["Normal"])
        rnt.links.new(rbsdf.outputs["BSDF"], ro.inputs["Surface"])

        # Mossy decaying woodland log / root mound behind the fern clump (classic wild Scottish fern habitat!)
        bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.13, depth=1.55, location=(-0.12, 0.56, 0.05))
        log_obj = bpy.context.active_object
        log_obj.name = "Mossy_Fallen_Log"
        log_obj.rotation_euler = (math.radians(87.0), math.radians(5.0), math.radians(74.0))
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.subdivide(number_cuts=12)
        bpy.ops.object.mode_set(mode="OBJECT")
        for v in log_obj.data.vertices:
            crag = 0.14 * math.sin(v.co.z * 9.0) * math.cos(v.co.x * 16.0) + 0.08 * math.sin(v.co.y * 24.0 + v.co.z * 14.0)
            v.co.x *= (1.0 + crag)
            v.co.y *= (1.0 + crag)
        log_obj.data.polygons.foreach_set("use_smooth", [True] * len(log_obj.data.polygons))
        log_obj.data.materials.append(rock_mat)

        # 5 half-buried mossy weathered boulders around the bank
        for ri in range(5):
            ang = ri * (2.0 * math.pi / 5.0) + rng.uniform(-0.35, 0.35)
            rad = rng.uniform(0.58, 1.25)
            rx, ry = rad * math.cos(ang), rad * math.sin(ang)
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=rng.uniform(0.10, 0.22), location=(rx, ry, ground_h(rx, ry) - 0.02))
            rk = bpy.context.active_object
            rk.scale = (rng.uniform(1.1, 1.8), rng.uniform(0.8, 1.4), rng.uniform(0.32, 0.52))
            for v in rk.data.vertices:
                n_d = 0.26 * math.sin(v.co.x * 18.0 + ri) * math.cos(v.co.y * 15.0) + 0.14 * math.sin(v.co.z * 24.0)
                v.co *= (1.0 + n_d)
            rk.data.polygons.foreach_set("use_smooth", [True] * len(rk.data.polygons))
            rk.data.materials.append(rock_mat)
    else:
        # Fallback procedural floor (for backwards compatibility)
        mat = bpy.data.materials.new("Scottish_Duff_Moss_Mat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.045, 0.032, 0.018, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.90
        ground.data.materials.append(mat)

    # Sparse natural woodland understory grass/wood-rush blades & fallen dark twigs poking through the real leaf litter!
    grass_mb = MeshBuilder("Woodland_Understory_Grass")
    for _ in range(210):
        rad = rng.uniform(0.18, 1.45)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        cx, cy = rad * math.cos(ang), rad * math.sin(ang)
        cz = ground_h(cx, cy) - 0.005
        g_len = rng.uniform(0.08, 0.28)
        g_wid = rng.uniform(0.0020, 0.0048)
        g_az = rng.uniform(0.0, 2.0 * math.pi)
        g_el = rng.uniform(0.55, 1.25)
        g_arch = rng.uniform(0.70, 1.55)
        dx, dy = math.cos(g_az), math.sin(g_az)
        sd = np.array([-dy, dx, 0.0])
        is_dry = rng.random() < 0.48
        c_g = (rng.uniform(0.15, 0.26), rng.uniform(0.11, 0.17), rng.uniform(0.045, 0.075), 1.0) if is_dry else (rng.uniform(0.08, 0.15), rng.uniform(0.15, 0.26), rng.uniform(0.035, 0.068), 1.0)
        verts, uvs, cols, faces = [], [], [], []
        p = np.array([cx, cy, cz])
        K = 7
        for i in range(K):
            s = i / (K - 1)
            el = g_el - g_arch * (s ** 1.4)
            if i > 0:
                p = p + np.array([math.cos(el) * dx, math.cos(el) * dy, math.sin(el)]) * (g_len / (K - 1))
            w = g_wid * (1.0 - 0.92 * (s ** 1.3))
            verts.extend([p - sd * w * 0.5, p + sd * w * 0.5])
            uvs.extend([(0.0, s), (1.0, s)])
            cols.extend([c_g, c_g])
        for i in range(K - 1):
            r0, r1 = 2 * i, 2 * (i + 1)
            faces.append((r0, r0 + 1, r1 + 1, r1))
        grass_mb.add_chunk(verts, faces, uvs, cols)
    grass_mb.to_blender_obj(make_stem_material())
    return ground


# ==============================================================================
# 5. Cycles RTX 4090 Setup & 5-Angle Diagnostic Camera Suite
# ==============================================================================
def setup_cycles_and_lighting():
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "CUDA")

    scene.cycles.samples = int(CFG["samples"])
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 10
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6
    # CRITICAL: 32 transparent bounces so dense layered fern pinnae NEVER turn black!
    scene.cycles.transparent_max_bounces = 32

    scene.render.resolution_x = int(CFG["res_x"])
    scene.render.resolution_y = int(CFG["res_y"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # TexelAtlas Blender Playbook: AgX color management (never Filmic hue-skew!)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0

    # REAL UK WOODLAND HDRI (Poly Haven CC0 epping_forest_01_2k.exr — genuine English woodland canopy light & reflections!)
    world = bpy.data.worlds.new("Scottish_Woodland_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")

    hdri_p = Path(CFG.get("hdri_path", str(BOT_V2 / "habitat_cc0/epping_forest_01_2k.exr")))
    if not hdri_p.is_absolute():
        hdri_p = ROOT / hdri_p
    if hdri_p.exists():
        bg.inputs["Strength"].default_value = float(CFG.get("hdri_strength", 1.35))
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = (0.0, 0.0, float(CFG.get("hdri_rot_z", 1.15)))
        nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(str(hdri_p), check_existing=True)
        nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
        nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Strength"].default_value = 1.65
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.04, 0.045, 0.03, 1.0)
        e_hor = ramp.color_ramp.elements.new(0.48)
        e_hor.color = (0.14, 0.18, 0.13, 1.0)
        e_sky = ramp.color_ramp.elements.new(0.65)
        e_sky.color = (0.58, 0.66, 0.72, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (0.78, 0.84, 0.90, 1.0)
        nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    # Gentle directional Scottish sky-break sun (supplements real HDRI without overpowering it!)
    sun_data = bpy.data.lights.new("Canopy_Sun", type="SUN")
    sun_data.energy = float(CFG.get("sun_energy", 1.45))
    sun_data.angle = math.radians(24.0)
    sun_data.color = (1.0, 0.98, 0.93)
    sun = bpy.data.objects.new("Canopy_Sun", sun_data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(46.0), math.radians(12.0), math.radians(145.0))
    return sun


def aim_camera(cam_obj, loc, target, lens=55.0, fstop=4.0, use_dof=True):
    cam_obj.location = mathutils.Vector(loc)
    direction = mathutils.Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.lens = lens
    cam_obj.data.clip_start = 0.005
    cam_obj.data.clip_end = 100.0
    cam_obj.data.dof.use_dof = use_dof
    if use_dof:
        cam_obj.data.dof.focus_distance = max(0.05, direction.length)
        cam_obj.data.dof.aperture_fstop = fstop


def export_bot3_with_uvs(leaf_mb: MeshBuilder, stem_mb: MeshBuilder, out_bin: Path, out_meta: Path):
    """Export WebGPU BOT3 binary mesh WITH REAL UV COORDINATES (fixing the zero-UV blocker in v1!)."""
    # Interleaved stride: pos(3f), normal_placeholder(3f), uv(2f), color(3f), flags(1f) = 12 floats = 48 bytes
    all_verts = []
    all_uvs = []
    all_cols = []
    all_tris = []
    for mb, mat_id in [(leaf_mb, 0.0), (stem_mb, 1.0)]:
        base = len(all_verts)
        all_verts.extend(mb.verts)
        all_uvs.extend(mb.uvs)
        all_cols.extend([(c[0], c[1], c[2], mat_id) for c in mb.cols])
        for f in mb.faces:
            for k in range(1, len(f) - 1):
                all_tris.append((base + f[0], base + f[k], base + f[k + 1]))

    V = np.asarray(all_verts, dtype=np.float32)
    T = np.asarray(all_tris, dtype=np.uint32)
    # Compute smooth vertex normals
    N = np.zeros_like(V)
    v0, v1, v2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(N, T[:, 0], fn)
    np.add.at(N, T[:, 1], fn)
    np.add.at(N, T[:, 2], fn)
    nlen = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(nlen > 1e-8, N / np.maximum(nlen, 1e-8), np.array([0.0, 0.0, 1.0], np.float32))

    UV = np.asarray(all_uvs, dtype=np.float32)
    C = np.asarray(all_cols, dtype=np.float32)
    interleaved = np.concatenate([V, N, UV, C], axis=1).astype(np.float32)

    with open(out_bin, "wb") as fp:
        fp.write(b"BOT4")
        fp.write(struct.pack("<II", len(V), len(T)))
        fp.write(interleaved.tobytes())
        fp.write(T.tobytes())

    out_meta.write_text(json.dumps({
        "format": "BOT4_UV",
        "vertex_count": int(len(V)),
        "triangle_count": int(len(T)),
        "stride_bytes": 48,
        "uv_verified_nonzero": bool(np.abs(UV).max() > 0.01),
        "atlas_dir": str(ATLAS_DIR),
    }, indent=2))


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    leaf_mb, stem_mb, ram_mb, rhiz_mb, macro_tgt = build_dryopteris_dilatata()
    mat_leaf = make_pinnule_material()
    mat_stem = make_stem_material()
    mat_ram = make_ramenta_material()

    leaf_obj = leaf_mb.to_blender_obj(mat_leaf)
    stem_obj = stem_mb.to_blender_obj(mat_stem)
    ram_obj = ram_mb.to_blender_obj(mat_ram)
    rhiz_obj = rhiz_mb.to_blender_obj(mat_ram)

    build_woodland_floor()
    sun = setup_cycles_and_lighting()

    cam_data = bpy.data.cameras.new("BotanyCam")
    cam = bpy.data.objects.new("BotanyCam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    n_tris_leaf = sum(len(f) - 2 for f in leaf_mb.faces)
    n_tris_stem = sum(len(f) - 2 for f in stem_mb.faces)
    n_tris_ram = sum(len(f) - 2 for f in ram_mb.faces)
    print(f"Built Dryopteris dilatata: leaf={n_tris_leaf:,} tris, stem={n_tris_stem:,} tris, ramenta={n_tris_ram:,} tris")

    # Export BOT4 WebGPU mesh with verified non-zero UVs!
    export_bot3_with_uvs(leaf_mb, stem_mb, OUT_DIR / "fern_v2.bot4", OUT_DIR / "fern_v2_meta.json")

    # Render 5 comprehensive diagnostic views!
    # 1. Hero in-situ Scottish woodland view (natural field-botanist 55-deg framing looking down onto crown + leaf litter, zero grey void!)
    aim_camera(cam, loc=(0.48, -0.56, 0.86), target=(0.0, 0.02, 0.18), lens=42.0, fstop=5.6, use_dof=True)
    bpy.context.scene.render.filepath = str(OUT_DIR / "hero_woodland.png")
    bpy.ops.render.render(write_still=True)

    # 2. Macro top-down / oblique pinna close-up (crisp unobstructed focus showing differentiated pinnae + leaf-litter gaps!)
    if macro_tgt is not None:
        c = macro_tgt["center"]
        u = macro_tgt["up"]
        fd = macro_tgt["frond_dir"]
        aim_camera(cam, loc=c + u * 0.27 + fd * 0.04, target=c, lens=80.0, fstop=8.0, use_dof=True)
    else:
        aim_camera(cam, loc=(0.24, -0.24, 0.56), target=(0.18, -0.05, 0.34), lens=80.0, fstop=8.0, use_dof=True)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_top.png")
    bpy.ops.render.render(write_still=True)

    # 3. Macro Backlit View (balanced warm sunlight streaming through crisp foreground pinna -> glowing vein filigree!)
    sun.rotation_euler = (math.radians(28.0), math.radians(10.0), math.radians(165.0))
    sun.data.energy = 6.2
    bl_data = bpy.data.lights.new("Backlight_Canopy_Gap", type="AREA")
    bl_data.energy = 52.0
    bl_data.size = 0.75
    bl_data.color = (1.0, 0.97, 0.84)
    bl_obj = bpy.data.objects.new("Backlight_Canopy_Gap", bl_data)
    bpy.context.collection.objects.link(bl_obj)
    if macro_tgt is not None:
        c = macro_tgt["center"]
        u = macro_tgt["up"]
        fd = macro_tgt["frond_dir"]
        bl_obj.location = mathutils.Vector(c - u * 0.35 + fd * 0.25)
        bl_obj.rotation_euler = (mathutils.Vector(c) - bl_obj.location).to_track_quat("-Z", "Y").to_euler()
        aim_camera(cam, loc=c + u * 0.22 - fd * 0.07, target=c, lens=85.0, fstop=8.0, use_dof=True)
    else:
        bl_obj.location = mathutils.Vector((0.10, 0.0, 0.05))
        aim_camera(cam, loc=(0.22, -0.28, 0.45), target=(0.10, 0.0, 0.32), lens=85.0, fstop=8.0, use_dof=True)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_backlight.png")
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(bl_obj, do_unlink=True)

    # 4. Macro Edge-On Grazing View (proves real 3D revolute cupping, quilted heightfield & wet waxy specular contrast!)
    sun.rotation_euler = (math.radians(58.0), math.radians(12.0), math.radians(-115.0))
    sun.data.energy = 4.2
    if macro_tgt is not None:
        c = macro_tgt["center"]
        t = macro_tgt["tangent"]
        u = macro_tgt["up"]
        aim_camera(cam, loc=c + t * 0.21 + u * 0.085, target=c - t * 0.03, lens=85.0, fstop=8.0, use_dof=True)
    else:
        aim_camera(cam, loc=(0.45, -0.10, 0.38), target=(0.12, 0.0, 0.32), lens=85.0, fstop=8.0, use_dof=True)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_edge_on.png")
    bpy.ops.render.render(write_still=True)

    # 5. Stipe Base & Ramenta Scales + Croziers Close-Up (directly comparable to dd_val_13_p0!)
    sun.rotation_euler = (math.radians(48.0), math.radians(10.0), math.radians(135.0))
    sun.data.energy = 3.8
    aim_camera(cam, loc=(0.20, -0.24, 0.16), target=(0.0, 0.0, 0.085), lens=85.0, fstop=6.3, use_dof=True)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_stipe_ramenta.png")
    bpy.ops.render.render(write_still=True)

    stats = {
        "cfg": CFG,
        "tris_leaf": n_tris_leaf,
        "tris_stem": n_tris_stem,
        "tris_ramenta": n_tris_ram,
        "tris_total": n_tris_leaf + n_tris_stem + n_tris_ram,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"Done in {stats['elapsed_s']}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
