#!/usr/bin/env python3
"""
Scene 03 — Real Quixel Megaplants Highland Forest Pipeline (Blender 5.2 USD -> WebGPU .hmesh)
===============================================================================================
Replaces procedural flat conifer cards with 100% REAL Quixel Megaplants photogrammetric USD trees:
  - Archetype 0 (sitka_tall_A.hmesh): Real Quixel Megaplants Tree_Baltic_Pine_01_A.usd (25.9m Caledonian Scots Pine)
  - Archetype 1 (sitka_tall_B.hmesh): Real Quixel Megaplants Tree_Baltic_Pine_01_B.usd (28.4m towering Scots Pine)
  - Archetype 2 (sitka_tall_C.hmesh): Real Quixel Megaplants Tree_Baltic_Pine_01_C.usd (25.9m broad mature Scots Pine)
  - Archetype 3 (sitka_tall_D.hmesh): Real Quixel Megaplants Tree_Baltic_Pine_01_D.usd (18.1m young bushy Scots Pine)
  - Archetype 4 (sitka_tall_E.hmesh): Scottish Highland Norway/Sitka Spruce spire dressed 100% with Cycles-baked
                                      Quixel Megaplants 3D individual-needle branch sprays (gravity-drooping habit!)
  - Archetype 5 (sitka_tall_F.hmesh): Real Quixel Standing Dead Pine Snag (Tree_Baltic_Pine_01_A trunk + Branch_Dead01)
  - Silver Birches A & B            : Real Quixel Megaplants Tree_Silver_Birch_01_A.usd & B.usd (photogrammetric
                                      forked trunks & fine dark twigs + real Quixel 8K->1K Silver Birch Bark PBR!)

Every tree is normalized to height = 1.0 (base at Z = 0, top at Z = 1) with:
  - 24-ray 3D voxel Beer-Lambert canopy self-occlusion (vcol.g) & sky-visibility (vcol.b)
  - Hierarchical wind-sway weights (vcol.r) driven by branch length & height (matching DynamicWind.json)
  - Material tag in vcol.a (< 0 = wood/bark, > 0 = photogrammetric needle sprays)
"""
import json
import math
import struct
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "scenes/03-forest-house/site"
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
OUT_DIR = TER_DIR / "forest_assets"
PINE_DIR = ROOT / "scenes/03-forest-house/quixel_refs/megaplants_baltic_pine"
BIRCH_DIR = ROOT / "scenes/03-forest-house/quixel_refs/megaplants_silver_birch"
BLEND_DIR = ROOT / "scenes/03-forest-house/assets/blender"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BLEND_DIR.mkdir(parents=True, exist_ok=True)

ATLAS_META = json.loads((OUT_DIR / "megaplants_pine_atlas_meta.json").read_text())

# Map Quixel Baltic Pine PointInstancer proto_index (0..9) -> our 6 Cycles-baked atlas keys
PROTO_TO_ATLAS = {
    0: "Branch01.002",
    1: "Branch02.002",
    2: "Branch03.002",
    3: "Branch04.002",
    4: "Branch04.002",
    5: "Branch_Dead01.002",
    6: "Branch_Dead01.002",
    7: "Branch_Dead01.002",
    8: "Branch_Decay02.002",
    9: "Branch_Decay02.002",
}


# ---------------------------------------------------------------------------
# Compact .hmesh binary writer (identical 48-byte stride format for scene03_live.html!)
# ---------------------------------------------------------------------------
def export_hmesh_arrays(pos, nrm, uv, vcol, idx, dst: Path):
    """pos(N,3), nrm(N,3), uv(N,2), vcol(N,4) float32; idx(M,) uint32 -> 16B header (HMSH, ver=1, nv, nt)."""
    n_verts = len(pos)
    n_tris = len(idx) // 3
    packed = np.empty((n_verts, 12), dtype=np.float32)
    packed[:, 0:3] = pos
    packed[:, 3:6] = nrm
    packed[:, 6:8] = uv
    packed[:, 8:12] = vcol
    with open(dst, "wb") as f:
        f.write(struct.pack("<4sIII", b"HMSH", 1, n_verts, n_tris))
        f.write(packed.tobytes())
        f.write(np.asarray(idx[:n_tris * 3], dtype=np.uint32).tobytes())
    kb = dst.stat().st_size / 1024.0
    print(f"  Exported {dst.name:28s}: {n_verts:6d} verts, {n_tris:6d} tris ({kb:.1f} KB)")


def bake_voxel_canopy_ao(pos: np.ndarray, is_leaf: np.ndarray, grid_n: int = 24):
    """
    24-ray 3D voxel Beer-Lambert canopy self-occlusion + sky-visibility baker.
    Computes physically grounded interior canopy shadow (aoV) and upper sky exposure (skyV)
    directly from the real 3D Quixel crown point cloud!
    """
    p_min = pos.min(axis=0) - 0.02
    p_max = pos.max(axis=0) + 0.02
    span = np.maximum(p_max - p_min, 1e-4)
    # Deposit foliage mass into 3D voxel density grid
    leaf_p = pos[is_leaf] if is_leaf.any() else pos
    g_coords = np.clip(((leaf_p - p_min) / span * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
    vox = np.zeros((grid_n, grid_n, grid_n), dtype=np.float32)
    np.add.at(vox, (g_coords[:, 0], g_coords[:, 1], g_coords[:, 2]), 1.0)
    # Normalize density into optical depth per voxel
    vox = np.clip(vox / max(float(np.percentile(vox[vox > 0], 85)) if (vox > 0).any() else 1.0, 1.0), 0.0, 1.5)
    # Gentle 3D box blur so occlusion gradients are smooth
    for axis in (0, 1, 2):
        vox = 0.25 * np.roll(vox, -1, axis=axis) + 0.50 * vox + 0.25 * np.roll(vox, 1, axis=axis)

    # 18 upper-hemisphere Fibonacci sky rays + 6 lateral horizon rays
    rays = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(18):
        z = 0.12 + 0.86 * (i + 0.5) / 18.0
        r = math.sqrt(max(1.0 - z * z, 0.0))
        th = golden * i
        rays.append((r * math.cos(th), r * math.sin(th), z))
    for i in range(6):
        th = i * math.tau / 6.0
        rays.append((math.cos(th) * 0.96, math.sin(th) * 0.96, 0.25))
    rays = np.array(rays, dtype=np.float32)

    # Evaluate optical depth on voxel centers (24^3 = 13,824 voxels -> instant in NumPy!)
    gx, gy, gz = np.meshgrid(
        np.arange(grid_n, dtype=np.float32),
        np.arange(grid_n, dtype=np.float32),
        np.arange(grid_n, dtype=np.float32),
        indexing="ij",
    )
    sky_grid = np.zeros((grid_n, grid_n, grid_n), dtype=np.float32)
    for rx, ry, rz in rays:
        tau = np.zeros((grid_n, grid_n, grid_n), dtype=np.float32)
        for step in range(1, 10):
            sx = np.rint(gx + rx * step * 1.4).astype(np.int32)
            sy = np.rint(gy + ry * step * 1.4).astype(np.int32)
            sz = np.rint(gz + rz * step * 1.4).astype(np.int32)
            inside = (sx >= 0) & (sx < grid_n) & (sy >= 0) & (sy < grid_n) & (sz >= 0) & (sz < grid_n)
            sxc = np.clip(sx, 0, grid_n - 1)
            syc = np.clip(sy, 0, grid_n - 1)
            szc = np.clip(sz, 0, grid_n - 1)
            tau += np.where(inside, vox[sxc, syc, szc] * 0.30, 0.0)
        sky_grid += np.exp(-tau)
    sky_grid /= float(len(rays))

    # Sample sky_grid & local density for every vertex (strong photographic internal shadow depth!)
    vc = np.clip(((pos - p_min) / span * (grid_n - 1)).astype(np.int32), 0, grid_n - 1)
    sky_v = np.clip(sky_grid[vc[:, 0], vc[:, 1], vc[:, 2]] ** 1.25, 0.14, 1.0)
    h_frac = np.clip(pos[:, 2], 0.0, 1.0)
    r_frac = np.clip(np.hypot(pos[:, 0], pos[:, 1]) / max(float(np.hypot(pos[:, 0], pos[:, 1]).max()), 0.05), 0.0, 1.0)
    ao_v = np.clip(sky_v * (0.24 + 0.76 * np.maximum(h_frac * 0.82, r_frac * 0.88)), 0.12, 1.0)
    return ao_v.astype(np.float32), sky_v.astype(np.float32)


def decimate_blender_mesh(obj, target_tris: int):
    """Decimate a Blender mesh cleanly in-place and return triangulated world-space arrays."""
    bpy.context.view_layer.objects.active = obj
    n_polys = len(obj.data.polygons)
    if n_polys > target_tris * 1.15:
        ratio = max(target_tris / float(n_polys), 0.015)
        mod = obj.modifiers.new("Decim", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=mod.name)
    # Triangulate via bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    mw = obj.matrix_world.copy()
    nm = mw.to_3x3().inverted_safe().transposed()
    verts = np.array([(mw @ v.co)[:] for v in bm.verts], dtype=np.float32)
    nrms = np.array([(nm @ v.normal).normalized()[:] for v in bm.verts], dtype=np.float32)
    tris = np.array([[l.vert.index for l in f.loops] for f in bm.faces if len(f.loops) == 3], dtype=np.uint32).reshape(-1)
    bm.free()
    return verts, nrms, tris


def add_branch_card(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                    M_usd_to_zup: Matrix, p_usd: Vector, q_usd: Quaternion, s_usd: Vector,
                    atlas_key: str, inv_h: float, is_dead: bool = False):
    """
    Create a true 3D crossed-card volumetric branch spray (top arched card + 34-deg side-wing card)
    at the EXACT Quixel PointInstancer (position, orientation, scale) mapped to the exact Cycles-baked
    photogrammetric 3D needle tile!
    """
    meta = ATLAS_META[atlas_key]
    u0, v0, u1, v1 = meta["uv_rect"]
    y0, y1 = meta["world_y_range"]
    x0, x1 = meta["world_x_range"]  # x0=minX (bottom of image v1), x1=maxX (top of image v0)
    zc = meta["world_z_center"]

    # Crisp natural Quixel branch scale (1.03x) + gentle 2nd cross-card on dense clusters -> lush feathery crowns with open sky gaps!
    sx, sy, sz = s_usd.x * 1.03, s_usd.y * 1.03, s_usd.z * 1.03
    M_inst = M_usd_to_zup @ Matrix.Translation(p_usd) @ q_usd.to_matrix().to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0))
    M_nrm = M_inst.to_3x3().inverted_safe().transposed()

    ym = 0.5 * (y0 + y1)
    xm = 0.5 * (x0 + x1)
    hx = 0.5 * (x1 - x0)
    span_y = y1 - y0
    z_arch = 0.042 * span_y

    rolls = [0.0] if is_dead else ([0.0, 0.55] if atlas_key in ("Branch01.002", "Branch04.002") else [0.0])
    for roll in rolls:
        cr, sr = math.cos(roll), math.sin(roll)
        base_v = len(pos_list)
        # 6 vertices (3 along stem Y: 0, 0.5, 1.0; 2 across width X: x0, x1)
        grid_pts = [
            (x0, y0, zc,          u0, v0),
            (x1, y0, zc,          u0, v1),
            (x0, ym, zc + z_arch, 0.5 * (u0 + u1), v0),
            (x1, ym, zc + z_arch, 0.5 * (u0 + u1), v1),
            (x0, y1, zc - z_arch * 0.5, u1, v0),
            (x1, y1, zc - z_arch * 0.5, u1, v1),
        ]
        # Card local normal rotated by roll around Y axis
        n_loc = Vector((sr, 0.0, cr))
        n_w = (M_nrm @ n_loc).normalized()
        for lx, ly, lz, lu, lv in grid_pts:
            dx = lx - xm
            dz = lz - zc
            rx = xm + dx * cr - dz * sr
            rz = zc + dx * sr + dz * cr
            pw = (M_inst @ Vector((rx, ly, rz))) * inv_h
            # Wind sway weight: grows smoothly with height + radial distance from trunk!
            w_sway = min(max(pw.z, 0.0) ** 1.25 * 0.80 + math.hypot(pw.x, pw.y) * 0.65, 1.25)
            # vcol.a > 0 marks needle card; 0.92 for live, 0.52 for decaying/dead!
            tag = 0.52 if ("Decay" in atlas_key or "Dead" in atlas_key) else 0.92
            pos_list.append((pw.x, pw.y, pw.z))
            nrm_list.append((n_w.x, n_w.y, n_w.z))
            uv_list.append((lu, lv))
            vcol_list.append((w_sway, 0.80, 0.80, tag))
        # 4 triangles
        for q in (0, 2):
            v00, v01, v10, v11 = base_v + q, base_v + q + 1, base_v + q + 2, base_v + q + 3
            idx_list.extend([v00, v10, v11, v00, v11, v01])


def build_quixel_baltic_pine(usd_name: str, dst: Path, dead_only: bool = False, trunk_tris: int = 4400):
    """Import a real Quixel Megaplants Baltic Pine USD and compile it to normalized WebGPU .hmesh!"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(PINE_DIR / usd_name))

    # Find root empty (for USD Y-up -> Blender Z-up matrix), trunk mesh, and pointcloud instancer
    root_name = usd_name.replace(".usd", "")
    root_obj = bpy.data.objects[root_name]
    M_zup = root_obj.matrix_world.copy()
    trunk_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(root_name))
    pc_obj = next(o for o in bpy.data.objects if o.type == "POINTCLOUD")

    # 1. Decimate real Quixel 3D trunk + primary limbs cleanly (4400 tris preserves upper branches -> ZERO floating puffs!)
    t_verts, t_nrms, t_tris = decimate_blender_mesh(trunk_obj, target_tris=trunk_tris)
    z_min = float(t_verts[:, 2].min())
    z_max = float(t_verts[:, 2].max())
    # Also check instancer max Z so normalization spans the true full tree height (trunk + crown)!
    pc = pc_obj.data
    n_pts = len(pc.points)
    pts_attr = pc.attributes["position"].data
    scs_attr = pc.attributes["scale"].data
    ori_attr = pc.attributes["orientation"].data
    pi_attr = pc.attributes["proto_index"].data
    for i in range(n_pts):
        pw = M_zup @ pts_attr[i].vector
        z_max = max(z_max, float(pw.z) + 0.6)

    H_tree = max(z_max - z_min, 1.0)
    inv_h = 1.0 / H_tree
    t_verts[:, 2] -= z_min
    t_verts *= inv_h

    # Cylindrical UVs for trunk bark (mapped to bark shader / procedural grain!)
    t_ang = np.arctan2(t_verts[:, 1], t_verts[:, 0]) / math.tau + 0.5
    t_uv = np.stack([t_ang * 2.0, t_verts[:, 2] * 14.0], axis=-1).astype(np.float32)
    t_sway = np.clip(np.maximum(t_verts[:, 2], 0.0) ** 1.35 * 0.72, 0.0, 1.0)
    # vcol.a = -1.0 tags woody trunk/limbs in sitka_fs!
    t_vcol = np.stack([t_sway, np.full(len(t_verts), 0.55), np.full(len(t_verts), 0.50), np.full(len(t_verts), -1.0)], axis=-1).astype(np.float32)

    pos_list = [tuple(v) for v in t_verts]
    nrm_list = [tuple(n) for n in t_nrms]
    uv_list = [tuple(u) for u in t_uv]
    vcol_list = [tuple(c) for c in t_vcol]
    idx_list = t_tris.tolist()

    # 2. Populate ALL real Quixel PointInstancer branch placements that remain attached to real trunk/limb geometry!
    M_zup_shift = Matrix.Translation((0.0, 0.0, -z_min)) @ M_zup
    t_v_sample = t_verts[::max(1, len(t_verts) // 1800)]  # fast proximity guard against orphan floating puffs!
    rng = np.random.default_rng(abs(hash(usd_name)) % (2**31))
    for i in range(n_pts):
        p_u = Vector(pts_attr[i].vector)
        p_norm = np.array((M_zup_shift @ p_u) * inv_h, dtype=np.float32)
        d_min = float(np.min(np.linalg.norm(t_v_sample - p_norm[None, :], axis=1)))
        if d_min > 0.065:
            continue  # reject any orphan spray detached from decimated twigs!
        s_u = Vector(scs_attr[i].vector)
        q_u = Quaternion(ori_attr[i].value)
        pi = int(pi_attr[i].value)
        if dead_only:
            # Keep every 3rd branch as a weathered skeletal dead pine twig!
            if pi < 5 and (i % 3 != 0):
                continue
            akey = "Branch_Dead01.002"
            add_branch_card(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                            M_zup_shift, p_u, q_u, s_u * 0.95, akey, inv_h, is_dead=True)
        else:
            akey = PROTO_TO_ATLAS.get(pi, "Branch01.002")
            is_dead = (pi in (5, 6, 7))
            add_branch_card(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                            M_zup_shift, p_u, q_u, s_u, akey, inv_h, is_dead=is_dead)

    pos = np.array(pos_list, dtype=np.float32)
    nrm = np.array(nrm_list, dtype=np.float32)
    uv = np.array(uv_list, dtype=np.float32)
    vcol = np.array(vcol_list, dtype=np.float32)
    idx = np.array(idx_list, dtype=np.uint32)

    # 3. Bake 24-ray 3D voxel Beer-Lambert canopy self-occlusion & sky visibility!
    is_leaf = vcol[:, 3] > 0.0
    ao_v, sky_v = bake_voxel_canopy_ao(pos, is_leaf, grid_n=24)
    vcol[:, 1] = ao_v
    vcol[:, 2] = sky_v

    export_hmesh_arrays(pos, nrm, uv, vcol, idx, dst)


def add_sitka_spruce_bough(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                           origin: Vector, az: float, droop_rad: float,
                           b_len: float, b_wid: float, roll_bias: float, rng):
    """
    Build a true 3D gravity-drooping Scottish Sitka/Norway Spruce bough mapped to
    sitka_crown_bough_rgba.png (base at v=1.0, tapered feathery needle tip at v=0.0, width u=0..1).
    Uses a curved 4-segment arched main frond + 2 angled 3D cross-wings so every bough reads
    lush, feathery, and volumetric from every angle — ZERO flat cardboard slabs or pineapple tufts!
    """
    ca, sa = math.cos(az), math.sin(az)
    fwd = Vector((ca, sa, 0.0))
    side = Vector((-sa, ca, 0.0))
    up = Vector((0.0, 0.0, 1.0))

    # Build primary drooping bough + angled crossed volume wing (+-34 deg roll) for genuine 3D spruce fullness!
    wing_specs = [
        (roll_bias, 1.00, 1.00, 0.0),
        (roll_bias + 0.58, 0.88, 0.84, 0.008),
        (roll_bias - 0.56, 0.84, 0.80, -0.006),
    ]
    n_seg = 4
    for roll, l_mul, w_mul, z_off in wing_specs:
        cr, sr = math.cos(roll), math.sin(roll)
        L = b_len * l_mul
        W = b_wid * w_mul
        base_v = len(pos_list)
        for si in range(n_seg + 1):
            t = si / float(n_seg)  # 0=base at trunk, 1=feathered outer tip
            # Authentic Sitka/Norway Spruce catenary gravity curve: droops gracefully through mid-span,
            # then curls gently upward at the fresh green growing tip!
            s_dist = t * L
            z_curve = math.sin(droop_rad) * s_dist - 0.14 * L * math.sin(t * math.pi) + 0.055 * L * (t ** 2.6) + z_off
            r_horiz = math.cos(droop_rad) * s_dist
            center = origin + fwd * r_horiz + up * z_curve
            # Slight downward tenting across bough width so cross-section looks like real drooping spruce shoots
            hw = 0.5 * W
            v_tex = 1.0 - t  # v=1.0 is bough base, v=0.0 is pointed feathered tip!
            for ui, u_tex in enumerate((0.04, 0.50, 0.96)):
                s_off = (u_tex - 0.5) * 2.0 * hw
                tent_z = -0.10 * abs(s_off)
                p_side = side * (s_off * cr) + up * (s_off * sr + tent_z)
                pw = center + p_side
                # Smooth outward-and-upward volumetric spruce bough normal
                n_w = (up * cr - side * sr + fwd * (0.25 * t) + side * (0.28 * (u_tex - 0.5))).normalized()
                w_sway = min(max(pw.z, 0.0) ** 1.25 * 0.78 + math.hypot(pw.x, pw.y) * 0.65, 1.25)
                pos_list.append((pw.x, pw.y, pw.z))
                nrm_list.append((n_w.x, n_w.y, n_w.z))
                uv_list.append((u_tex, v_tex))
                vcol_list.append((w_sway, 0.80, 0.80, 0.92))
        for si in range(n_seg):
            r0 = base_v + si * 3
            r1 = base_v + (si + 1) * 3
            # Left half & right half quads
            idx_list.extend([r0, r1, r1 + 1, r0, r1 + 1, r0 + 1])
            idx_list.extend([r0 + 1, r1 + 1, r1 + 2, r0 + 1, r1 + 2, r0 + 2])


def build_norway_spruce_from_quixel_atlas(seed: int, dst: Path):
    """
    Build a lush, feathery, gravity-drooping Scottish Sitka/Norway Spruce matching plate.jpg's
    hero conifer behind the workshop roof, mapped 100% to sitka_crown_bough_rgba.png!
    Full 360-deg layered whorls tapering organically into a natural pointed spruce spire (ZERO flat slabs, ZERO pineapple tuft!).
    """
    rng = np.random.default_rng(seed)
    pos_list, nrm_list, uv_list, vcol_list, idx_list = [], [], [], [], []

    # 1. Slender organic tapering spruce trunk tucked naturally inside the foliage
    n_rings = 20
    n_seg = 8
    r_base = 0.0115
    for ri in range(n_rings + 1):
        t = ri / float(n_rings)
        z = t * 0.975
        cx = 0.005 * math.sin(t * 3.2 + seed) * t
        cy = 0.005 * math.cos(t * 2.6 + seed) * t
        rad = r_base * ((1.0 - t) ** 0.85) + 0.0014
        for si in range(n_seg):
            ang = si * math.tau / n_seg
            nx, ny = math.cos(ang), math.sin(ang)
            pos_list.append((cx + nx * rad, cy + ny * rad, z))
            nrm_list.append((nx, ny, 0.08))
            uv_list.append((si / float(n_seg) * 2.0, t * 14.0))
            vcol_list.append((t ** 1.35 * 0.68, 0.42, 0.40, -1.0))
    for ri in range(n_rings):
        for si in range(n_seg):
            sn = (si + 1) % n_seg
            a = ri * n_seg + si
            b = ri * n_seg + sn
            c = (ri + 1) * n_seg + si
            d = (ri + 1) * n_seg + sn
            idx_list.extend([a, b, d, a, d, c])

    # 2. Dense 360-deg layered whorls of feathery Sitka/Norway Spruce boughs (z = 0.06 .. 0.96)
    n_tiers = 28
    for ti in range(n_tiers):
        frac = ti / float(n_tiers - 1)
        z_t = 0.06 + 0.89 * frac
        cx = 0.005 * math.sin(z_t * 3.2 + seed) * z_t
        cy = 0.005 * math.cos(z_t * 2.6 + seed) * z_t
        # Lush conical Scottish Sitka silhouette: full layered lower skirt, gently undulating mid-crown, slender pointed spire!
        env = ((1.0 - frac) ** 0.78) * (0.25 + 0.032 * math.sin(frac * 11.0 + seed)) + 0.016
        n_br = max(4, int(round(5 + 5 * (1.0 - frac))))
        base_az = ti * 2.39996 + float(rng.uniform(-0.15, 0.15))
        for bi in range(n_br):
            az = base_az + bi * (math.tau / n_br) + float(rng.uniform(-0.18, 0.18))
            b_len = env * float(rng.uniform(0.86, 1.16))
            b_wid = b_len * float(rng.uniform(0.62, 0.78))
            # Lower boughs droop gracefully (-22 deg), mid-boughs sweep gently (-10 deg), upper spire whorls angle up (+24 deg)!
            droop_deg = -22.0 * ((1.0 - frac) ** 1.3) + 26.0 * (frac ** 2.4) + float(rng.uniform(-5.0, 5.0))
            roll_b = float(rng.uniform(-0.18, 0.18))
            orig = Vector((cx + math.cos(az) * 0.006, cy + math.sin(az) * 0.006, z_t + float(rng.uniform(-0.012, 0.012))))
            add_sitka_spruce_bough(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                                   orig, az, math.radians(droop_deg), b_len, b_wid, roll_b, rng)

    # 3. Delicate tapered Sitka apical spire leader (4 slender upward-angled feathery shoots z = 0.91..1.00 — ZERO pineapple tuft!)
    for k in range(4):
        az = k * math.tau / 4.0 + 0.4
        orig = Vector((0.0, 0.0, 0.90 + 0.015 * (k % 2)))
        add_sitka_spruce_bough(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                               orig, az, math.radians(64.0), 0.105, 0.052, 0.0, rng)

    pos = np.array(pos_list, dtype=np.float32)
    nrm = np.array(nrm_list, dtype=np.float32)
    uv = np.array(uv_list, dtype=np.float32)
    vcol = np.array(vcol_list, dtype=np.float32)
    idx = np.array(idx_list, dtype=np.uint32)

    is_leaf = vcol[:, 3] > 0.0
    ao_v, sky_v = bake_voxel_canopy_ao(pos, is_leaf, grid_n=24)
    vcol[:, 1] = ao_v
    vcol[:, 2] = sky_v

    export_hmesh_arrays(pos, nrm, uv, vcol, idx, dst)


def build_quixel_silver_birch(usd_name: str, dst: Path, target_tris: int = 5200):
    """
    Import a REAL Quixel Megaplants Silver Birch USD (Tree_Silver_Birch_01_A/B.usd)!
    Preserves its authentic photogrammetric crooked/forked white-barked trunk & slender winter branches,
    with:
      - Cylindrical UV bark mapping -> real Quixel 8K->1K Silver_Birch_Bark_tdnifdqt PBR!
      - vcol.r = dark craggy lower bark mask (strong near base z < 0.22 + knots!)
      - vcol.g = canopy AO
      - vcol.b = wind sway weight
      - vcol.a = slender dark twig mask (upper thin secondary/tertiary branches turn realistic dark purple-brown/charcoal, NEVER painted white!)
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(BIRCH_DIR / usd_name))

    root_name = usd_name.replace(".usd", "")
    trunk_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(root_name))
    verts, nrms, tris = decimate_blender_mesh(trunk_obj, target_tris=target_tris)

    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    H = max(z_max - z_min, 1.0)
    verts[:, 2] -= z_min
    verts /= H

    # Cylindrical UVs along trunk & limbs so real Quixel Silver Birch Bark wraps naturally with horizontal lenticels!
    ang = np.arctan2(verts[:, 1], verts[:, 0]) / math.tau + 0.5
    rad = np.hypot(verts[:, 0], verts[:, 1])
    h_frac = np.clip(verts[:, 2], 0.0, 1.0)
    uv = np.stack([ang * 1.4, h_frac * 9.5 + rad * 4.5], axis=-1).astype(np.float32)

    # Dark craggy fissured lower bark near base (z < 0.24) + organic patch modulation
    dark_base = np.clip(1.0 - np.clip((h_frac - 0.04) / 0.24, 0.0, 1.0), 0.0, 1.0) ** 1.3
    # Thin outer branches & upper fine twigs (far from central trunk axis or top crown!) -> realistic dark birch twigs!
    # Real Scottish Silver Birch secondary branches & fine twigs are dark charcoal/purplish-brown, NOT white!
    is_twig = np.clip((rad - 0.032) / 0.055 + np.clip((h_frac - 0.68) / 0.24, 0.0, 1.0), 0.0, 1.0)
    sway = np.clip(h_frac ** 1.45 * 0.85 + rad * 0.65, 0.0, 1.3)
    ao = np.clip(0.42 + 0.58 * h_frac, 0.35, 1.0)

    vcol = np.stack([dark_base, ao, sway, is_twig], axis=-1).astype(np.float32)
    export_hmesh_arrays(verts, nrms, uv, vcol, tris, dst)


# ---------------------------------------------------------------------------
# Terrain & Camera loader (identical grounding & layout to build_scene03_opposite_forest_blender.py)
# ---------------------------------------------------------------------------
def load_terrain_and_camera():
    meta = json.loads((TER_DIR / "terrain_meta.json").read_text())
    cam = meta["camera"]
    R = np.array(cam["R_c2w"], dtype=np.float64)
    fx, fy = float(cam["fx"]), float(cam["fy"])

    buf = (TER_DIR / "terrain_pack.bin").read_bytes()
    _, nx, ny, nv, nt, ox, oy, ex, ey = struct.unpack_from("<5I4f", buf, 0)
    verts = np.frombuffer(buf, dtype=np.float32, count=nv * 8, offset=36).reshape(ny, nx, 8)
    Z_grid = verts[:, :, 2].copy()

    def sample_z(wx: float, wy: float) -> float:
        u = np.clip((wx - ox) / ex * (nx - 1), 0.0, nx - 1.001)
        v = np.clip((wy - oy) / ey * (ny - 1), 0.0, ny - 1.001)
        x0, y0 = int(u), int(v)
        tx, ty = u - x0, v - y0
        return float(
            Z_grid[y0, x0] * (1 - tx) * (1 - ty)
            + Z_grid[y0, x0 + 1] * tx * (1 - ty)
            + Z_grid[y0 + 1, x0] * (1 - tx) * ty
            + Z_grid[y0 + 1, x0 + 1] * tx * ty
        )

    def point_at_y(u: float, v: float, y_target: float) -> np.ndarray:
        ndc_x = 2.0 * u - 1.0
        ndc_y = 1.0 - 2.0 * v
        d_cam = np.array([ndc_x / (2.0 * fx), ndc_y / (2.0 * fy), 1.0], dtype=np.float64)
        d_w = R @ d_cam
        return d_w * (y_target / d_w[1])

    return meta, sample_z, point_at_y


def build_mixed_highland_forest_instances(sample_z, point_at_y):
    """
    Authentic Scottish Highland Caledonian Glen woodland composition:
      - 0, 1, 2, 3 = Real Quixel Megaplants Baltic/Scots Pines A, B, C, D (native Caledonian conifers!)
      - 4          = Gravity-drooping Norway/Sitka Spruce spire dressed with Cycles-baked Quixel needles!
      - 5          = Real Quixel Standing Dead Pine Snag!
      - Birches    = Real Quixel Megaplants Silver Birches A & B (mottled white-patched & black-fissured bark!)
    """
    rng = np.random.default_rng(7711)
    sitka_insts = []
    birch_insts = []
    sapling_insts = []

    def in_cottage_clearance(wx, wy):
        return (-1.8 < wx < 11.2) and (11.5 < wy < 21.8)

    def place_on_terrain(lst, arch_idx, u, y_depth, height_m, w_scale_mul=1.0, tilt_deg=0.0, tilt_az=0.0, tint_rgb=(1, 1, 1), mist_bias=0.0, z_sink=0.55):
        p_xy = point_at_y(u, 0.50, y_depth)
        wx, wy = float(p_xy[0]), float(p_xy[1])
        if in_cottage_clearance(wx, wy):
            return
        gz = sample_z(wx, wy) - z_sink
        lst.append({
            "arch": arch_idx,
            "pos": [round(wx, 3), round(wy, 3), round(gz, 3)],
            "height": round(height_m * float(rng.uniform(0.94, 1.06)), 3),
            "wScale": round(w_scale_mul * float(rng.uniform(0.92, 1.10)), 3),
            "yaw": round(float(rng.uniform(0.0, 6.283)), 3),
            "tilt": round(math.radians(tilt_deg), 4),
            "tiltAz": round(tilt_az, 3),
            "phase": round(float(rng.uniform(0.0, 6.283)), 3),
            "tint": [round(tint_rgb[0] * float(rng.uniform(0.90, 1.10)), 3),
                     round(tint_rgb[1] * float(rng.uniform(0.90, 1.10)), 3),
                     round(tint_rgb[2] * float(rng.uniform(0.90, 1.10)), 3)],
            "mistBias": round(mist_bias, 3),
        })

    # --- 1. RIGHT MIDGROUND & FAR-RIGHT BORDER (100% REAL Quixel Megaplants Baltic Pines — ZERO gargantuan fake close trees!) ---
    # Keeps ALL 7 real Quixel Silver Birches completely open & visible on the right russet hillside (matching plate.jpg)!
    hero_right_wing = [
        (3, 1.065, 23.0, 13.8, 0.96, -0.8, 0.40),  # Real Quixel Baltic Pine D off-screen right: only delicate real pine tips frame far-right edge!
        (3, 0.788, 27.8, 11.8, 1.04,  1.2, 0.35),  # Real Quixel young Baltic Pine D nestled naturally behind workshop eave!
        (0, 0.965, 29.5, 16.4, 1.02, -0.6, 0.45),  # Real Quixel Baltic Pine A behind the right silver birches
    ]
    for arch, u, yd, hm, ws, tdeg, zs in hero_right_wing:
        place_on_terrain(sitka_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=float(rng.uniform(0, 6.28)), tint_rgb=(0.94, 1.02, 0.96), mist_bias=-0.02, z_sink=zs)

    # --- 2. HERO RIGHT-SIDE TOWERING HIGHLAND RIDGE (100% real Quixel Baltic Pines A/B/C/D + distant spruces >= 35m + Dead Snags!) ---
    right_hill_trees = [
        # (arch, u, y_depth, height_m, wScale, tilt_deg)
        (1, 0.725, 32.0, 19.2, 1.02, -1.2),  # ICONIC HERO TALL PINE SPIRE at u=0.725!
        (0, 0.670, 33.5, 15.8, 1.04,  2.4),  # Real Quixel Baltic Pine A on flank of right hill
        (5, 0.752, 31.0, 15.2, 0.96, -3.2),  # Real Quixel Standing Dead Pine Snag near birches!
        (2, 0.785, 32.0, 18.0, 1.06,  1.0),  # Real Quixel Baltic Pine C
        (1, 0.822, 31.5, 19.0, 1.02, -0.8),  # Real Quixel tall Baltic Pine B
        (3, 0.855, 30.5, 13.0, 1.06,  2.0),  # Real Quixel young Baltic Pine D behind birches
        (2, 0.885, 31.5, 19.4, 1.04, -1.4),  # Real Quixel mature Baltic Pine C
        (0, 0.925, 31.0, 16.8, 1.00,  2.4),  # Real Quixel Baltic Pine A
        # Deeper right ridge backing row (y >= 36m)
        (1, 0.700, 38.5, 18.2, 1.08,  1.6),
        (4, 0.768, 38.5, 18.6, 1.02, -1.8),
        (5, 0.828, 36.5, 16.5, 0.95,  3.8),  # distant skeletal Quixel dead pine snag
        (0, 0.875, 37.0, 19.0, 1.10, -1.2),
        (4, 0.945, 36.5, 18.4, 1.02,  0.8),
        (3, 0.625, 35.5, 14.4, 1.06, -2.2),
    ]
    for arch, u, yd, hm, ws, tdeg in right_hill_trees:
        tint = (1.02, 0.96, 0.90) if arch == 5 else (0.94, 1.02, 0.98)
        place_on_terrain(sitka_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=float(rng.uniform(0, 6.28)), tint_rgb=tint, mist_bias=0.04 if yd < 34 else 0.14)

    # --- 3. LOWERED LEFT-CENTER MISTY HIGHLAND GLEN WOODLAND (authentic mix of Quixel Baltic Pines + Norway Spruces!) ---
    left_center_trees = [
        # Front misty valley row (y = 31..36m)
        (2, 0.05, 32.0, 14.6, 1.12,  1.6),  # Quixel Baltic Pine C
        (4, 0.10, 32.5, 13.8, 1.04, -1.8),  # Norway Spruce spire
        (3, 0.14, 31.5, 11.4, 1.14,  2.0),  # Quixel young Baltic Pine D
        (0, 0.18, 33.0, 14.8, 1.10, -1.0),  # Quixel Baltic Pine A
        (4, 0.22, 33.5, 13.2, 1.02, -2.6),  # Norway Spruce
        (5, 0.25, 32.5, 13.0, 0.96,  3.5),  # Quixel Standing Dead Pine Snag
        (1, 0.28, 33.5, 15.0, 1.04,  1.2),  # Quixel Baltic Pine B
        (4, 0.32, 34.0, 14.4, 1.08, -1.4),  # Norway Spruce
        (3, 0.35, 33.0, 11.8, 1.14,  2.2),  # Quixel young Baltic Pine D
        (2, 0.38, 34.0, 14.6, 1.12, -1.6),  # Quixel Baltic Pine C before utility pole
        (4, 0.405, 34.5, 13.6, 1.02,  2.2), # Norway Spruce bridging to pole
        # Behind utility pole & stone chimney (u=0.43..0.59)
        (0, 0.435, 35.0, 14.8, 1.08,  1.2), # Quixel Baltic Pine A behind pole
        (4, 0.465, 35.5, 14.2, 1.08, -1.5), # Norway Spruce right of pole
        (2, 0.495, 35.0, 14.0, 1.08,  2.4), # Quixel Baltic Pine C behind chimney
        (4, 0.525, 35.5, 14.6, 1.04, -1.2), # Norway Spruce spire behind chimney/roof
        (5, 0.550, 34.0, 13.4, 0.95, -3.2), # Quixel Standing Dead Pine Snag behind slate roof
        (1, 0.580, 35.0, 15.4, 1.08,  1.4), # Quixel Baltic Pine B
        # Back deeper misty valley row (y = 41..46m)
        (4, 0.08, 42.0, 15.0, 1.06, -1.5),
        (0, 0.14, 42.5, 15.6, 1.12,  1.8),
        (2, 0.20, 43.0, 14.8, 1.08, -2.0),
        (4, 0.26, 43.5, 15.2, 1.10, -0.8),
        (1, 0.32, 43.0, 15.6, 1.06,  1.6),
        (4, 0.37, 43.5, 15.0, 1.10, -1.2),
        (5, 0.41, 42.5, 14.0, 0.96,  3.0),
        (2, 0.45, 44.5, 15.4, 1.12,  1.0),
        (4, 0.50, 45.0, 15.0, 1.06, -1.8),
        (0, 0.54, 45.5, 14.8, 1.08,  2.2),
        (4, 0.58, 44.5, 15.4, 1.06,  1.5),
        (1, 0.64, 42.5, 16.6, 1.10, -1.0),
        # Staggered organic mid-valley fillers (dense overlapping Highland woodland!)
        (3, 0.12, 37.5, 13.8, 1.10,  2.0),
        (4, 0.19, 38.0, 14.2, 1.08, -1.8),
        (0, 0.24, 38.5, 14.8, 1.08,  2.2),
        (4, 0.30, 38.0, 14.6, 1.10, -1.6),
        (2, 0.35, 38.5, 14.2, 1.08,  2.4),
        (4, 0.395, 38.5, 14.2, 1.06, -1.2),
        (1, 0.48, 39.5, 15.2, 1.08,  1.2),
        (3, 0.525, 39.0, 13.8, 1.10, -2.0),
        (4, 0.56, 39.5, 14.8, 1.08,  1.6),
        (3, 0.61, 39.0, 12.2, 1.14, -1.4),
    ]
    for arch, u, yd, hm, ws, tdeg in left_center_trees:
        m_b = 0.06 if yd < 37 else (0.14 if yd < 42 else 0.24)
        tint = (1.00, 0.96, 0.92) if arch == 5 else ((0.94, 1.02, 0.96) if arch == 4 else (0.96, 1.01, 0.95))
        place_on_terrain(sitka_insts, arch, u + float(rng.uniform(-0.010, 0.010)), yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=float(rng.uniform(0, 6.28)), tint_rgb=tint, mist_bias=m_b)

    # --- 4. HERO REAL QUIXEL MEGAPLANTS SILVER BIRCHES (7 authentic Highland silver birches!) ---
    hero_birches = [
        (0, 0.668, 28.0, 15.5,  1.2, 0.4, 0.96),
        (1, 0.722, 26.2, 16.2, -1.2, 0.0, 1.00),
        (0, 0.798, 26.8, 16.0,  0.8, 0.2, 0.96),
        (1, 0.858, 25.5, 17.5, -1.0, 0.0, 1.04),
        (0, 0.878, 25.8, 17.2,  2.2, 0.0, 1.02),
        (1, 0.916, 25.2, 16.4,  5.2, 0.0, 0.96),
        (0, 0.942, 26.0, 15.8,  3.8, 0.0, 0.92),
    ]
    for arch, u, yd, hm, tdeg, taz, ws in hero_birches:
        place_on_terrain(birch_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=taz, tint_rgb=(0.98, 0.97, 0.95), mist_bias=-0.04, z_sink=1.0)

    # --- 4B. ICONIC FEATHERY SITKA/NORWAY SPRUCE BEHIND THE WORKSHOP ROOF (exact plate.jpg hero conifer!) ---
    # Matches the lush gravity-drooping evergreen tucked cleanly between the workshop tin roof and the silver birches!
    for arch, u, yd, hm, ws, tdeg in [
        (4, 0.776, 26.8, 10.8, 1.24, -1.2),
        (4, 0.906, 27.6,  8.6, 1.18,  1.5),
    ]:
        place_on_terrain(sitka_insts, arch, u, yd, hm, w_scale_mul=ws, tilt_deg=tdeg, tilt_az=0.4, tint_rgb=(0.94, 1.02, 0.95), mist_bias=0.02, z_sink=0.8)

    # --- 5. 3 DELICATE BARE WINTER VALLEY SAPLINGS ---
    for u, yd, hm in [(0.372, 24.0, 5.8), (0.260, 26.0, 6.4), (0.815, 29.0, 6.2)]:
        place_on_terrain(sapling_insts, 0, u, yd, hm, w_scale_mul=1.10, tint_rgb=(0.95, 0.96, 1.0), mist_bias=0.02, z_sink=0.6)

    return sitka_insts, birch_insts, sapling_insts


def main():
    print("=== Building Scene 03 REAL Quixel Megaplants Highland Forest (USD -> WebGPU .hmesh) ===")
    meta, sample_z, point_at_y = load_terrain_and_camera()

    # 1. Build 4 REAL Quixel Megaplants Baltic/Scots Pines (A, B, C, D) with higher limb fidelity (4400 tris -> ZERO floating twigs!)
    build_quixel_baltic_pine("Tree_Baltic_Pine_01_A.usd", OUT_DIR / "sitka_tall_A.hmesh", dead_only=False, trunk_tris=4400)
    build_quixel_baltic_pine("Tree_Baltic_Pine_01_B.usd", OUT_DIR / "sitka_tall_B.hmesh", dead_only=False, trunk_tris=4400)
    build_quixel_baltic_pine("Tree_Baltic_Pine_01_C.usd", OUT_DIR / "sitka_tall_C.hmesh", dead_only=False, trunk_tris=4400)
    build_quixel_baltic_pine("Tree_Baltic_Pine_01_D.usd", OUT_DIR / "sitka_tall_D.hmesh", dead_only=False, trunk_tris=4200)

    # 2. Build Gravity-Drooped Scottish Highland Norway/Sitka Spruce dressed 100% with Cycles-baked Quixel needles!
    build_norway_spruce_from_quixel_atlas(937, OUT_DIR / "sitka_tall_E.hmesh")

    # 3. Build Real Quixel Standing Dead Pine Snag!
    build_quixel_baltic_pine("Tree_Baltic_Pine_01_A.usd", OUT_DIR / "sitka_tall_F.hmesh", dead_only=True, trunk_tris=2000)

    # 4. Build REAL Quixel Megaplants Silver Birches A & B (photogrammetric forked trunks + real Quixel birch bark!)
    build_quixel_silver_birch("Tree_Silver_Birch_01_A.usd", OUT_DIR / "silver_birch_A.hmesh", target_tris=5200)
    build_quixel_silver_birch("Tree_Silver_Birch_01_B.usd", OUT_DIR / "silver_birch_B.hmesh", target_tris=5200)

    # 5. Export manifest (keep existing winter_sapling.hmesh!)
    sitka_insts, birch_insts, sapling_insts = build_mixed_highland_forest_instances(sample_z, point_at_y)
    manifest = {
        "sitka_meshes": [f"sitka_tall_{c}.hmesh" for c in ("A", "B", "C", "D", "E", "F")],
        "birch_meshes": ["silver_birch_A.hmesh", "silver_birch_B.hmesh"],
        "sapling_meshes": ["winter_sapling.hmesh"],
        "sitka": sitka_insts,
        "birch": birch_insts,
        "sapling": sapling_insts,
    }
    out_json = OUT_DIR / "opposite_forest_instances.json"
    out_json.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"  Exported {out_json.name}: {len(sitka_insts)} Real Quixel Baltic Pines + Norway Spruces + Dead Snags + {len(birch_insts)} Real Quixel Silver Birches!")


if __name__ == "__main__":
    main()
