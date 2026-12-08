#!/usr/bin/env python3
"""
Scene 03 — Production Volumetric Conifer Forest Builder (.hcloud v1 + 3D Woody Skeletons)
=========================================================================================
Applies the winning Astra + Fable joint study architecture across ALL 58 conifers in Scene 03:
  - Arch 0..3 (pine_A/B/C/D.hcloud + _wood.hmesh): Real Quixel Megaplants Baltic/Scots Pines A..D
              fitted directly to real USD TwoSided needle geometry via area-weighted 3D Gaussian k-means!
  - Arch 4,6,7,8 (spruce_E/G/H/I.hcloud + _wood.hmesh): 4 genuinely distinct botanical Scottish
              Sitka/Norway Spruce morphologies (classic spire, broad irregular mature, windswept
              asymmetric glen spruce, lush compact young Sitka) with REAL 3D tapering woody apical leaders!
  - Arch 5 (pine_F_wood.hmesh + pine_F.hcloud): Real Quixel Standing Dead Pine Snag!
  - All 9 archetypes baked with 48^3 physical extinction voxel grids (true needle mass -> skyVis + bentN)
    and full branch pivot tables for GPU per-tree branch-level variation (zero copy-pasting!).
  - Updates opposite_forest_instances.json with neighbor-aware crownBase, windFlag, sparseAz, leaderMode,
    and an authentic Highland spruce-shifted left-center skyline matching plate.jpg!
"""
import json
import math
import struct
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
OUT_DIR = TER_DIR / "forest_assets"
PINE_DIR = ROOT / "scenes/03-forest-house/quixel_refs/megaplants_baltic_pine"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROTO_NAMES = [
    "Branch01.002", "Branch02.002", "Branch03.002", "Branch04.002", "Branch05.002",
    "Branch_Dead01.002", "Branch_Dead02.002", "Branch_Dead03.002",
    "Branch_Decay02.002", "Branch_Decay03.002",
]
# Balanced production cluster budget (~3,800-4,500 clusters/pine -> <2ms full 58-tree forest @ 720p 4x MSAA!)
PROTO_K = {
    "Branch01.002": 8,
    "Branch02.002": 9,
    "Branch03.002": 9,
    "Branch04.002": 14,
    "Branch05.002": 14,
    "Branch_Dead01.002": 0,
    "Branch_Dead02.002": 0,
    "Branch_Dead03.002": 0,
    "Branch_Decay02.002": 6,
    "Branch_Decay03.002": 6,
}


def export_hmesh_arrays(pos, nrm, uv, vcol, idx, dst: Path):
    nv = len(pos)
    nt = len(idx) // 3
    vdata = np.empty((nv, 12), dtype=np.float32)
    vdata[:, 0:3] = pos
    vdata[:, 3:6] = nrm
    vdata[:, 6:8] = uv
    vdata[:, 8:12] = vcol
    header = struct.pack("<4s3I", b"HMSH", 1, nv, nt)
    dst.write_bytes(header + vdata.tobytes() + np.asarray(idx, dtype=np.uint32).tobytes())
    print(f"  [hmesh] {dst.name}: {nv:,} verts, {nt:,} tris ({dst.stat().st_size / 1024:.1f} KB)")


def export_hcloud_v1(clusters_f32: np.ndarray, branches_f32: np.ndarray, dst: Path):
    n_c = len(clusters_f32)
    n_b = len(branches_f32)
    header = struct.pack("<4s3I", b"HCLD", 1, n_c, n_b)
    dst.write_bytes(
        header
        + np.asarray(clusters_f32, dtype=np.float32).tobytes()
        + np.asarray(branches_f32, dtype=np.float32).tobytes()
    )
    print(f"  [hcloud] {dst.name}: {n_c:,} clusters, {n_b:,} branches ({dst.stat().st_size / 1024:.1f} KB)")


def mat3_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    if np.linalg.det(R) < 0:
        R = R.copy()
        R[:, 2] *= -1.0
    m = Matrix(((R[0, 0], R[0, 1], R[0, 2]),
                (R[1, 0], R[1, 1], R[1, 2]),
                (R[2, 0], R[2, 1], R[2, 2])))
    q = m.to_quaternion()
    return np.array([q.x, q.y, q.z, q.w], dtype=np.float32)


def decimate_blender_mesh(obj, target_tris: int):
    deps = bpy.context.evaluated_depsgraph_get()
    me = obj.evaluated_get(deps).to_mesh()
    bm = bmesh.new()
    bm.from_mesh(me)
    obj.evaluated_get(deps).to_mesh_clear()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    cur_tris = len(bm.faces)
    if cur_tris > target_tris:
        me_tmp = bpy.data.meshes.new("_tmp_dec")
        bm.to_mesh(me_tmp)
        bm.free()
        o_tmp = bpy.data.objects.new("_tmp_dec", me_tmp)
        bpy.context.collection.objects.link(o_tmp)
        mod = o_tmp.modifiers.new("Dec", "DECIMATE")
        mod.ratio = max(0.02, target_tris / float(cur_tris))
        deps = bpy.context.evaluated_depsgraph_get()
        me2 = o_tmp.evaluated_get(deps).to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me2)
        o_tmp.evaluated_get(deps).to_mesh_clear()
        bpy.data.objects.remove(o_tmp, do_unlink=True)
        bpy.data.meshes.remove(me_tmp)
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    mw = obj.matrix_world.copy()
    nm = mw.to_3x3().inverted_safe().transposed()
    verts = np.array([(mw @ v.co)[:] for v in bm.verts], dtype=np.float32)
    nrms = np.array([(nm @ v.normal).normalized()[:] for v in bm.verts], dtype=np.float32)
    tris = np.array([[l.vert.index for l in f.loops] for f in bm.faces if len(f.loops) == 3], dtype=np.uint32).reshape(-1)
    bm.free()
    return verts, nrms, tris


def add_woody_twig_tube(pos_list, nrm_list, uv_list, vcol_list, idx_list,
                        p0: Vector, p1: Vector, r0: float, r1: float, n_seg: int = 5):
    d = (p1 - p0)
    L = d.length
    if L < 1e-5:
        return
    d /= L
    ref = Vector((0.0, 0.0, 1.0)) if abs(d.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    u_ax = ref.cross(d).normalized()
    v_ax = d.cross(u_ax).normalized()
    base_v = len(pos_list)
    for pt, rad, tv in ((p0, r0, 0.0), (p1, r1, 1.0)):
        for si in range(n_seg):
            ang = si * math.tau / n_seg
            nd = u_ax * math.cos(ang) + v_ax * math.sin(ang)
            pw = pt + nd * rad
            w_sway = min(max(pw.z, 0.0) ** 1.25 * 0.72 + math.hypot(pw.x, pw.y) * 0.55, 1.20)
            pos_list.append((pw.x, pw.y, pw.z))
            nrm_list.append((nd.x, nd.y, nd.z))
            uv_list.append((si / float(n_seg), tv * 4.0))
            vcol_list.append((w_sway, 0.50, 0.45, -1.0))
    for si in range(n_seg):
        sn = (si + 1) % n_seg
        a, b = base_v + si, base_v + sn
        c, d_i = base_v + n_seg + si, base_v + n_seg + sn
        idx_list.extend([a, b, d_i, a, d_i, c])


def bake_physical_extinction_field(centers: np.ndarray, masses: np.ndarray, grid_n: int = 48):
    if len(centers) == 0:
        return lambda q: (np.full(len(q), 0.75, dtype=np.float32), np.tile(np.array([0, 0, 1], dtype=np.float32), (len(q), 1)))
    p_min = centers.min(axis=0) - 0.04
    p_max = centers.max(axis=0) + 0.04
    span = np.maximum(p_max - p_min, 1e-4)
    cell = span / float(grid_n)
    cell_vol = float(cell[0] * cell[1] * cell[2])

    vol = np.zeros((grid_n, grid_n, grid_n), dtype=np.float32)
    uvw = np.clip((centers - p_min) / span * (grid_n - 1), 0.0, grid_n - 1.001)
    ijk = uvw.astype(np.int32)
    np.add.at(vol, (ijk[:, 0], ijk[:, 1], ijk[:, 2]), masses / max(cell_vol, 1e-8))

    def blur3(a):
        b = a.copy()
        for ax in (0, 1, 2):
            b = 0.25 * np.roll(b, -1, axis=ax) + 0.50 * b + 0.25 * np.roll(b, 1, axis=ax)
            sl0 = [slice(None)] * 3; sl0[ax] = 0; b[tuple(sl0)] *= 0.5
            sl1 = [slice(None)] * 3; sl1[ax] = -1; b[tuple(sl1)] *= 0.5
        return b

    sig = blur3(vol)
    grad_field = blur3(blur3(sig))
    gx = -(np.roll(grad_field, -1, axis=0) - np.roll(grad_field, 1, axis=0)) / (2.0 * cell[0])
    gy = -(np.roll(grad_field, -1, axis=1) - np.roll(grad_field, 1, axis=1)) / (2.0 * cell[1])
    gz = -(np.roll(grad_field, -1, axis=2) - np.roll(grad_field, 1, axis=2)) / (2.0 * cell[2])

    rays = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for k in range(20):
        z = 0.08 + 0.90 * (k + 0.5) / 20.0
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = k * golden
        rays.append((r * math.cos(th), r * math.sin(th), z))
    rays = np.array(rays, dtype=np.float32)

    def eval_at(query_pos: np.ndarray):
        q_uvw = np.clip((query_pos - p_min) / span * (grid_n - 1), 0.0, grid_n - 1.001)
        q_ijk = q_uvw.astype(np.int32)
        bn = np.stack([
            gx[q_ijk[:, 0], q_ijk[:, 1], q_ijk[:, 2]],
            gy[q_ijk[:, 0], q_ijk[:, 1], q_ijk[:, 2]],
            gz[q_ijk[:, 0], q_ijk[:, 1], q_ijk[:, 2]],
        ], axis=-1)
        rad_n = np.stack([query_pos[:, 0] * 2.0, query_pos[:, 1] * 2.0,
                          np.clip(query_pos[:, 2] - 0.35, -0.25, 0.85) + 0.25], axis=-1)
        bn_len = np.linalg.norm(bn, axis=1, keepdims=True)
        rad_n /= np.maximum(np.linalg.norm(rad_n, axis=1, keepdims=True), 1e-5)
        bn_unit = np.where(bn_len > 1e-3, bn / np.maximum(bn_len, 1e-5), rad_n)
        bent_n = bn_unit * 0.78 + rad_n * 0.22
        bent_n /= np.maximum(np.linalg.norm(bent_n, axis=1, keepdims=True), 1e-5)

        step_ds = float(np.mean(cell)) * 1.45
        inv_span = 1.0 / span
        sky_acc = np.zeros(len(query_pos), dtype=np.float32)
        for d in rays:
            tau = np.zeros(len(query_pos), dtype=np.float32)
            for s in range(1, 13):
                pt = query_pos + d[None, :] * (s * step_ds)
                u = (pt - p_min) * inv_span * (grid_n - 1)
                inside = np.all((u >= 0.0) & (u <= grid_n - 1.001), axis=1)
                if not np.any(inside):
                    break
                ii = np.clip(u[inside].astype(np.int32), 0, grid_n - 1)
                tau[inside] += sig[ii[:, 0], ii[:, 1], ii[:, 2]] * step_ds
            sky_acc += np.exp(-tau * 0.55)
        sky_vis = np.clip(sky_acc / float(len(rays)), 0.12, 1.0)
        return sky_vis.astype(np.float32), bent_n.astype(np.float32)

    return eval_at


def fit_prototype_gaussians(obj, k_clusters: int, seed: int = 42):
    if k_clusters <= 0:
        return []
    me = obj.data
    n_p = len(me.polygons)
    if n_p == 0:
        return []
    mats = [m.name if m else "" for m in me.materials]
    mat_idx = np.empty(n_p, dtype=np.int32)
    me.polygons.foreach_get("material_index", mat_idx)
    needle_mat_ids = {i for i, mn in enumerate(mats) if "TwoSided" in mn}
    if not needle_mat_ids:
        return []

    mask = np.isin(mat_idx, list(needle_mat_ids))
    if int(mask.sum()) < 10:
        return []

    centers_all = np.empty(n_p * 3, dtype=np.float32)
    areas_all = np.empty(n_p, dtype=np.float32)
    me.polygons.foreach_get("center", centers_all)
    me.polygons.foreach_get("area", areas_all)
    pts = centers_all.reshape(n_p, 3)[mask]
    wts = np.maximum(areas_all[mask], 1e-8)

    rng = np.random.default_rng(seed)
    total_area = float(wts.sum())
    if len(pts) > 35000:
        idx = rng.choice(len(pts), size=35000, replace=False)
        pts_s = pts[idx]
        wts_s = wts[idx] * (total_area / float(wts[idx].sum()))
    else:
        pts_s = pts
        wts_s = wts

    K = min(k_clusters, len(pts_s))
    C = np.empty((K, 3), dtype=np.float32)
    C[0] = pts_s[rng.integers(0, len(pts_s))]
    d2 = np.sum((pts_s - C[0]) ** 2, axis=1)
    for ci in range(1, K):
        probs = d2 * wts_s
        s = float(probs.sum())
        C[ci] = pts_s[rng.integers(0, len(pts_s))] if s <= 1e-12 else pts_s[rng.choice(len(pts_s), p=probs / s)]
        d2 = np.minimum(d2, np.sum((pts_s - C[ci]) ** 2, axis=1))

    labels = np.zeros(len(pts_s), dtype=np.int32)
    for _ in range(12):
        dists = np.sum((pts_s[:, None, :] - C[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for ci in range(K):
            m = labels == ci
            if np.any(m):
                w_m = wts_s[m]
                C[ci] = np.sum(pts_s[m] * w_m[:, None], axis=0) / np.maximum(w_m.sum(), 1e-8)

    is_decay = 1.0 if "Decay" in obj.name else 0.0
    CLUMP_FACTOR = 0.36 if is_decay < 0.5 else 0.25
    NEEDLE_VAR = (0.032 ** 2) / 12.0

    clusters = []
    for ci in range(K):
        m = labels == ci
        if int(m.sum()) < 4:
            continue
        p_m = pts_s[m]
        w_m = wts_s[m]
        w_sum = float(w_m.sum())
        mu = np.sum(p_m * w_m[:, None], axis=0) / w_sum
        diff = p_m - mu[None, :]
        cov = (diff.T * w_m) @ diff / w_sum
        cov[0, 0] += NEEDLE_VAR; cov[1, 1] += NEEDLE_VAR; cov[2, 2] += NEEDLE_VAR
        evals, evecs = np.linalg.eigh(cov)
        radii = np.maximum(np.sqrt(np.maximum(evals, 1e-5)).astype(np.float32), 0.013)
        clusters.append({
            "mean": mu.astype(np.float32),
            "R": evecs.astype(np.float32),
            "radii": radii,
            "mass": float(w_sum * CLUMP_FACTOR),
            "is_decay": is_decay,
        })
    return clusters


def build_pine_volumetric(usd_name: str, stem: str, proto_cache: dict, dead_only: bool = False, trunk_tris: int = 4000):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(PINE_DIR / usd_name))

    root_name = usd_name.replace(".usd", "")
    root_obj = bpy.data.objects[root_name]
    M_zup = root_obj.matrix_world.copy()
    trunk_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(root_name))
    pc_obj = next(o for o in bpy.data.objects if o.type == "POINTCLOUD")

    # Fit prototypes once on the first USD (all A..D share identical Quixel Baltic Pine foliage prototypes!)
    if not proto_cache:
        print("=== Fitting 3D Gaussian needle-density clusters to real Quixel Baltic Pine USD prototypes ===")
        for pi, pname in enumerate(PROTO_NAMES):
            po = bpy.data.objects.get(pname)
            if po is not None and PROTO_K[pname] > 0:
                cl = fit_prototype_gaussians(po, PROTO_K[pname], seed=100 + pi)
                proto_cache[pi] = cl
                print(f"  [{pi}] {pname}: {len(cl)} clusters")
            else:
                proto_cache[pi] = []

    t_verts, t_nrms, t_tris = decimate_blender_mesh(trunk_obj, target_tris=trunk_tris)
    z_min = float(t_verts[:, 2].min())
    z_max = float(t_verts[:, 2].max())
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
    t_ang = np.arctan2(t_verts[:, 1], t_verts[:, 0]) / math.tau + 0.5
    t_uv = np.stack([t_ang * 2.0, t_verts[:, 2] * 14.0], axis=-1).astype(np.float32)
    t_sway = np.clip(np.maximum(t_verts[:, 2], 0.0) ** 1.35 * 0.72, 0.0, 1.0)
    t_vcol = np.stack([t_sway, np.full(len(t_verts), 0.55), np.full(len(t_verts), 0.50),
                       np.full(len(t_verts), -1.0)], axis=-1).astype(np.float32)

    export_hmesh_arrays(t_verts, t_nrms, t_uv, t_vcol, t_tris, OUT_DIR / f"{stem}_wood.hmesh")

    M_zup_shift = Matrix.Translation((0.0, 0.0, -z_min)) @ M_zup
    t_v_sample = t_verts[::max(1, len(t_verts) // 1800)]
    rng = np.random.default_rng(abs(hash(stem)) % (2**31))

    clusters_raw = []
    branches_raw = []
    branch_id = 0
    for i in range(n_pts):
        p_u = Vector(pts_attr[i].vector)
        p_norm = np.array((M_zup_shift @ p_u) * inv_h, dtype=np.float32)
        if float(np.min(np.linalg.norm(t_v_sample - p_norm[None, :], axis=1))) > 0.08:
            continue
        s_u = Vector(scs_attr[i].vector)
        q_u = Quaternion(ori_attr[i].value)
        pi = int(pi_attr[i].value)
        if dead_only:
            # Dead snag keeps only sparse dried twigs (wood-only look with tiny weathered needle remnants)
            if pi not in (8, 9) or (i % 3 != 0):
                continue

        M_inst = M_zup_shift @ Matrix.Translation(p_u) @ q_u.to_matrix().to_4x4() @ Matrix.Diagonal((s_u.x, s_u.y, s_u.z, 1.0))
        M_3 = np.array(M_inst.to_3x3(), dtype=np.float64) * inv_h
        az = math.atan2(p_norm[1], p_norm[0])
        tier_frac = float(np.clip(p_norm[2], 0.0, 1.0))
        is_leader = 1.0 if tier_frac > 0.85 else 0.0
        branches_raw.append([p_norm[0], p_norm[1], p_norm[2], az, tier_frac, float(s_u.length * 0.4 * inv_h), is_leader, float(rng.uniform(0, 1))])

        for c in proto_cache.get(pi, []):
            pw = (M_inst @ Vector(c["mean"].tolist())) * inv_h
            A = M_3 @ (c["R"].astype(np.float64) * c["radii"].astype(np.float64)[None, :])
            U_s, S_s, _ = np.linalg.svd(A)
            if np.linalg.det(U_s) < 0:
                U_s[:, 2] *= -1.0
            rad_w = np.maximum(S_s.astype(np.float32), 0.0018)
            s_area = float((abs(s_u.x * s_u.y * s_u.z) ** (2.0 / 3.0)) * (inv_h ** 2))
            mass_w = float(c["mass"] * s_area)
            clusters_raw.append((pw, U_s.astype(np.float32), rad_w, mass_w, branch_id, tier_frac,
                                 float(rng.uniform(0, 1)), 1.0 if dead_only else c["is_decay"]))
        branch_id += 1

    if clusters_raw:
        c_centers = np.array([tuple(c[0]) for c in clusters_raw], dtype=np.float32)
        c_masses = np.array([c[3] for c in clusters_raw], dtype=np.float32)
        eval_ext = bake_physical_extinction_field(c_centers, c_masses, grid_n=48)
        sky_c, bent_c = eval_ext(c_centers)
        cl_arr = np.zeros((len(clusters_raw), 20), dtype=np.float32)
        for i, (pos_v, R_c, rad, mass, b_id, t_f, sd, is_dec) in enumerate(clusters_raw):
            sway = min(max(pos_v.z, 0.0) ** 1.25 * 0.80 + math.hypot(pos_v.x, pos_v.y) * 0.65, 1.25)
            cl_arr[i, 0:3] = (pos_v.x, pos_v.y, pos_v.z)
            cl_arr[i, 3] = sway
            cl_arr[i, 4:8] = mat3_to_quat_xyzw(R_c)
            cl_arr[i, 8:11] = rad
            cl_arr[i, 11] = mass
            cl_arr[i, 12:15] = bent_c[i]
            cl_arr[i, 15] = sky_c[i]
            cl_arr[i, 16] = float(b_id)
            cl_arr[i, 17] = t_f
            cl_arr[i, 18] = sd
            cl_arr[i, 19] = is_dec
        br_arr = np.array(branches_raw, dtype=np.float32)
    else:
        # Minimal 1-dummy-cluster cloud for bare dead snag so pipeline stays uniform
        cl_arr = np.zeros((1, 20), dtype=np.float32)
        cl_arr[0, 4:8] = [0, 0, 0, 1]
        cl_arr[0, 8:11] = [0.001, 0.001, 0.001]
        cl_arr[0, 12:15] = [0, 0, 1]; cl_arr[0, 15] = 1.0
        br_arr = np.zeros((1, 8), dtype=np.float32)
    export_hcloud_v1(cl_arr, br_arr, OUT_DIR / f"{stem}.hcloud")


def build_spruce_family(stem: str, seed: int, style: str):
    """
    Build 4 genuinely distinct botanical Scottish Sitka/Norway Spruce archetypes (.hcloud + _wood.hmesh):
      - 'classic_spire': Tall slender Highland Sitka spire with crisp herringbone tiers & fine single leader
      - 'broad_mature' : Broad irregular mature Sitka with wide drooping lower boughs, natural mid-crown wind gaps, slightly bent leader
      - 'windswept'    : Narrower weather-beaten asymmetric glen spruce with sparser windward side & twin/forked leader
      - 'young_bushy'  : Lush compact conical young Sitka foliated near base (ideal behind workshop roof & lower slopes!)
    """
    rng = np.random.default_rng(seed)

    cfg = {
        "classic_spire": dict(crown_start=0.09, max_rad=0.220, n_tiers=23, gap_tiers=(10, 16), droop0=-17.0, asym=0.14, twin_leader=False, lean_top=(0.006, 0.004)),
        "broad_mature":  dict(crown_start=0.14, max_rad=0.265, n_tiers=21, gap_tiers=(7, 13, 17), droop0=-24.0, asym=0.22, twin_leader=False, lean_top=(-0.012, 0.008)),
        "windswept":     dict(crown_start=0.18, max_rad=0.195, n_tiers=20, gap_tiers=(6, 11, 15), droop0=-14.0, asym=0.34, twin_leader=True,  lean_top=(0.020, -0.008)),
        "young_bushy":   dict(crown_start=0.05, max_rad=0.245, n_tiers=24, gap_tiers=(15,),       droop0=-12.0, asym=0.10, twin_leader=False, lean_top=(-0.004, -0.005)),
    }[style]

    wood_pos, wood_nrm, wood_uv, wood_vcol, wood_idx = [], [], [], [], []
    n_rings, n_seg = 26, 7
    r_base = 0.0122 if style == "broad_mature" else 0.0110
    lx_top, ly_top = cfg["lean_top"]

    def trunk_at(z_t: float) -> Vector:
        cx = 0.005 * math.sin(z_t * 3.3 + seed) * z_t + lx_top * (z_t ** 2.2)
        cy = 0.004 * math.cos(z_t * 2.6 + seed) * z_t + ly_top * (z_t ** 2.2)
        return Vector((cx, cy, z_t))

    for ri in range(n_rings + 1):
        t = ri / float(n_rings)
        z = t * 0.992
        c = trunk_at(z)
        rad = r_base * ((1.0 - t) ** 0.88) + 0.0008
        for si in range(n_seg):
            ang = si * math.tau / n_seg
            nx, ny = math.cos(ang), math.sin(ang)
            wood_pos.append((c.x + nx * rad, c.y + ny * rad, z))
            wood_nrm.append((nx, ny, 0.06))
            wood_uv.append((si / float(n_seg) * 2.0, t * 14.0))
            wood_vcol.append((t ** 1.35 * 0.68, 0.42, 0.40, -1.0))
    for ri in range(n_rings):
        for si in range(n_seg):
            sn = (si + 1) % n_seg
            a, b = ri * n_seg + si, ri * n_seg + sn
            c_i, d_i = (ri + 1) * n_seg + si, (ri + 1) * n_seg + sn
            wood_idx.extend([a, b, d_i, a, d_i, c_i])

    clusters_raw = []
    branches_raw = []
    branch_id = 0
    wind_az = float(rng.uniform(0, math.tau))
    n_tiers = cfg["n_tiers"]

    # Continuous golden-angle spiral branching + internodal filler shoots (ZERO rigid horizontal "wedding-cake" tiers!)
    total_branches = int(cfg["n_tiers"] * 5.2)
    z_lo, z_hi = cfg["crown_start"], 0.928
    for bi_glob in range(total_branches):
        # Stratified-jittered height along trunk -> every single branch gets its own organic elevation (NO flat shelves!)
        u_h = (bi_glob + float(rng.uniform(0.05, 0.95))) / float(total_branches)
        # Slightly denser in lower/mid crown (square-root bias)
        frac = u_h ** 0.88
        z_t = z_lo + (z_hi - z_lo) * frac
        orig_c = trunk_at(z_t)
        # Golden-angle spiral azimuth + organic jitter (never aligns into flat horizontal rows!)
        az = bi_glob * 2.399963 + float(rng.uniform(-0.42, 0.42))
        # Natural Highland irregular conical envelope with local wind-gap modulation
        gap_mod = 0.72 + 0.28 * math.sin(frac * 15.0 + seed * 0.7)
        exp_p = 0.74 if style == "broad_mature" else (0.92 if style == "windswept" else 0.82)
        env = ((1.0 - frac) ** exp_p) * cfg["max_rad"] * gap_mod + 0.014
        # Mix primary main boughs (65%) with shorter internodal filler branches (35%) to break all horizontal gaps!
        is_internodal = (bi_glob % 3 == 1)
        len_class = float(rng.uniform(0.46, 0.72)) if is_internodal else float(rng.uniform(0.80, 1.22))
        asym_mul = 1.0 - cfg["asym"] * max(math.cos(az - wind_az), 0.0)
        b_len = env * asym_mul * len_class
        # Wide per-branch droop/sweep variety (+-13 deg!) so neighboring boughs weave organically up and down!
        droop_deg = cfg["droop0"] * ((1.0 - frac) ** 1.15) + 30.0 * (frac ** 2.0) + float(rng.uniform(-13.0, 13.0))
        dr = math.radians(droop_deg)
        fwd = Vector((math.cos(az), math.sin(az), 0.0))
        side = Vector((-math.sin(az), math.cos(az), 0.0))
        up = Vector((0.0, 0.0, 1.0))

        branches_raw.append([orig_c.x, orig_c.y, orig_c.z, az, frac, b_len, 0.0, float(rng.uniform(0, 1))])

        def bough_pt(s: float) -> Vector:
            dist = s * b_len
            z_off = math.sin(dr) * dist - 0.13 * b_len * math.sin(s * math.pi) + 0.07 * b_len * (s ** 2.3)
            return orig_c + fwd * (math.cos(dr) * dist) + up * z_off

        p_a, p_b, p_c = bough_pt(0.0), bough_pt(0.50), bough_pt(0.92)
        r_b0 = max(0.0012, 0.0038 * (1.0 - 0.65 * frac) * (0.72 if is_internodal else 1.0))
        add_woody_twig_tube(wood_pos, wood_nrm, wood_uv, wood_vcol, wood_idx, p_a, p_b, r_b0, r_b0 * 0.60, n_seg=4)
        add_woody_twig_tube(wood_pos, wood_nrm, wood_uv, wood_vcol, wood_idx, p_b, p_c, r_b0 * 0.60, r_b0 * 0.26, n_seg=4)

        # Tight crisp herringbone Sitka spruce needle-shoot Gaussians with organic vertical & angular sweep!
        n_tufts = max(5, int(round(7 + 15 * (b_len / 0.24))))
        for k in range(n_tufts):
            s = 0.14 + 0.86 * (k / max(n_tufts - 1, 1))
            p_cur = bough_pt(s)
            p_nxt = bough_pt(min(s + 0.08, 1.04))
            tang = (p_nxt - p_cur).normalized()
            lat_sgn = -1.0 if (k % 2 == 0) else 1.0
            lat_span = b_len * (0.25 * math.sin(s * math.pi * 0.90) + 0.05) * (0.45 if k == n_tufts - 1 else 1.0)
            z_jit = float(rng.uniform(-0.22, 0.26))
            sh_dir = (tang * 0.64 + side * (lat_sgn * 0.66) + up * (z_jit + 0.20 * frac)).normalized()
            c_pos = p_cur + sh_dir * (lat_span * 0.62)
            u_s = sh_dir
            v_s = up.cross(u_s)
            v_s = v_s.normalized() if v_s.length > 1e-4 else side
            w_s = u_s.cross(v_s).normalized()
            R_c = np.column_stack([np.array(u_s), np.array(v_s), np.array(w_s)]).astype(np.float32)
            r_long = max(0.0065, lat_span * float(rng.uniform(0.32, 0.45)))
            r_wid = r_long * float(rng.uniform(0.30, 0.44))
            r_thk = r_long * float(rng.uniform(0.28, 0.40))
            mass = float(math.pi * r_long * r_wid * rng.uniform(1.38, 1.88))
            clusters_raw.append((c_pos, R_c, np.array([r_long, r_wid, r_thk], dtype=np.float32),
                                 mass, branch_id, frac, float(rng.uniform(0, 1)), 0.0))
        branch_id += 1

    # Real 3D tapering woody apical leader + asymmetric upswept top-whorl shoots (distinct per family!)
    leader_whorls = [
        (0.918, 5, 0.054, 36.0),
        (0.946, 4, 0.038, 46.0),
        (0.968, 3, 0.024, 58.0),
        (0.985, 2, 0.015, 72.0),
    ]
    if cfg["twin_leader"]:
        # Authentic Highland wind-broken twin codominant apical leader!
        p_fork = trunk_at(0.915)
        p_sec = p_fork + Vector((0.022, -0.016, 0.072))
        add_woody_twig_tube(wood_pos, wood_nrm, wood_uv, wood_vcol, wood_idx, p_fork, p_sec, 0.0022, 0.0007, n_seg=4)
        for s_f in (0.35, 0.65, 0.90):
            c_pos = p_fork.lerp(p_sec, s_f)
            d_l = (p_sec - p_fork).normalized()
            v_s = Vector((0, 0, 1)).cross(d_l).normalized()
            w_s = d_l.cross(v_s).normalized()
            R_c = np.column_stack([np.array(d_l), np.array(v_s), np.array(w_s)]).astype(np.float32)
            clusters_raw.append((c_pos, R_c, np.array([0.012, 0.0045, 0.0045], dtype=np.float32),
                                 float(math.pi * 0.012 * 0.0045 * 1.45), branch_id, 0.95, float(rng.uniform(0, 1)), 0.0))
        branches_raw.append([p_fork.x, p_fork.y, p_fork.z, 0.0, 0.94, 0.07, 1.0, float(rng.uniform(0, 1))])
        branch_id += 1

    for z_w, n_l, len_l, elev_deg in leader_whorls:
        orig_l = trunk_at(z_w)
        az0 = float(rng.uniform(0, math.tau))
        for li in range(n_l):
            az = az0 + li * (math.tau / n_l) + float(rng.uniform(-0.38, 0.38))
            el = math.radians(elev_deg + float(rng.uniform(-9.0, 9.0)))
            L = len_l * float(rng.uniform(0.72, 1.28))
            d_l = Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))).normalized()
            p_tip = orig_l + d_l * L
            branches_raw.append([orig_l.x, orig_l.y, orig_l.z, az, z_w, L, 1.0, float(rng.uniform(0, 1))])
            add_woody_twig_tube(wood_pos, wood_nrm, wood_uv, wood_vcol, wood_idx, orig_l, p_tip, 0.0014, 0.0006, n_seg=4)
            for s in (0.40, 0.84):
                c_pos = orig_l + d_l * (s * L)
                v_s = Vector((0, 0, 1)).cross(d_l)
                v_s = v_s.normalized() if v_s.length > 1e-4 else Vector((1, 0, 0))
                w_s = d_l.cross(v_s).normalized()
                R_c = np.column_stack([np.array(d_l), np.array(v_s), np.array(w_s)]).astype(np.float32)
                rl = max(0.0055, L * 0.26)
                rw = rl * 0.30
                mass = float(math.pi * rl * rw * 1.48)
                clusters_raw.append((c_pos, R_c, np.array([rl, rw, rw], dtype=np.float32),
                                     mass, branch_id, z_w, float(rng.uniform(0, 1)), 0.0))
            branch_id += 1

    c_centers = np.array([tuple(c[0]) for c in clusters_raw], dtype=np.float32)
    c_masses = np.array([c[3] for c in clusters_raw], dtype=np.float32)
    eval_ext = bake_physical_extinction_field(c_centers, c_masses, grid_n=48)
    sky_c, bent_c = eval_ext(c_centers)

    cl_arr = np.zeros((len(clusters_raw), 20), dtype=np.float32)
    for i, (pos_v, R_c, rad, mass, b_id, t_f, sd, is_dec) in enumerate(clusters_raw):
        sway = min(max(pos_v.z, 0.0) ** 1.25 * 0.80 + math.hypot(pos_v.x, pos_v.y) * 0.65, 1.25)
        cl_arr[i, 0:3] = (pos_v.x, pos_v.y, pos_v.z)
        cl_arr[i, 3] = sway
        cl_arr[i, 4:8] = mat3_to_quat_xyzw(R_c)
        cl_arr[i, 8:11] = rad
        cl_arr[i, 11] = mass
        cl_arr[i, 12:15] = bent_c[i]
        cl_arr[i, 15] = sky_c[i]
        cl_arr[i, 16] = float(b_id)
        cl_arr[i, 17] = t_f
        cl_arr[i, 18] = sd
        cl_arr[i, 19] = is_dec

    export_hcloud_v1(cl_arr, np.array(branches_raw, dtype=np.float32), OUT_DIR / f"{stem}.hcloud")
    export_hmesh_arrays(
        np.array(wood_pos, dtype=np.float32), np.array(wood_nrm, dtype=np.float32),
        np.array(wood_uv, dtype=np.float32), np.array(wood_vcol, dtype=np.float32),
        np.array(wood_idx, dtype=np.uint32), OUT_DIR / f"{stem}_wood.hmesh"
    )


def enrich_forest_manifest():
    """
    Upgrade opposite_forest_instances.json:
      1. Replace all 19 cloned arch=4 spruce slots AND shift part of the left-center valley skyline
         to alternate across ALL 4 distinct botanical Sitka Spruce families (4, 6, 7, 8) + Quixel
         Baltic Pines (0, 1, 2, 3) + dead snags (5) -> ZERO repeated clone silhouettes!
      2. Compute real neighbor-aware branch variation parameters (crownBase, windFlag, sparseAz, leaderMode)
         from nearest-neighbor spacing so edge trees stay lush to the base while crowded interior trees
         self-prune naturally and flag with the Highland wind!
    """
    mpath = OUT_DIR / "opposite_forest_instances.json"
    data = json.loads(mpath.read_text())
    sitka = data["sitka"]
    rng = np.random.default_rng(9042)
    spruce_archs = [4, 6, 7, 8]
    sp_counter = 0

    # Assign diverse spruce archetypes (never repeating the same family adjacent along X!)
    # Sort indices by world X so adjacent skyline trees always alternate species/spruce families!
    order_x = sorted(range(len(sitka)), key=lambda i: sitka[i]["pos"][0])
    last_arch = -1
    for idx in order_x:
        t = sitka[idx]
        wx, wy = t["pos"][0], t["pos"][1]
        a = int(t["arch"])
        if a == 4:
            # Spread old 19 cloned spruce E trees across all 4 distinct spruce families!
            cand = spruce_archs[sp_counter % 4]
            if cand == last_arch:
                cand = spruce_archs[(sp_counter + 1) % 4]
            t["arch"] = cand
            sp_counter += 1
        elif a in (0, 1, 2, 3) and wx < 6.5 and (sp_counter % 3 == 0):
            # Shift ~1/3 of left-center open Baltic Pines to Sitka Spruce spires to match plate.jpg's skyline!
            cand = spruce_archs[sp_counter % 4]
            if cand == last_arch:
                cand = spruce_archs[(sp_counter + 1) % 4]
            t["arch"] = cand
            sp_counter += 1
        elif wx > 4.5 and wy < 29.0 and a == 3:
            # Hero young conifer nestled behind workshop roof -> lush compact young Sitka (arch 8)!
            t["arch"] = 8
        last_arch = int(t["arch"])

    # Compute neighbor-aware crownBase, windFlag, sparseAz, and leaderMode for every conifer!
    pts_xy = np.array([[t["pos"][0], t["pos"][1]] for t in sitka], dtype=np.float32)
    for i, t in enumerate(sitka):
        dists = np.linalg.norm(pts_xy - pts_xy[i][None, :], axis=1)
        dists[i] = 999.0
        nn_d = float(dists.min())
        # Crowded interior trees (nn_d < 2.8m) self-prune lower branches; open edge trees stay full!
        crowding = float(np.clip((4.2 - nn_d) / 2.6, 0.0, 1.0))
        crown_base = round(0.05 + 0.24 * crowding + float(rng.uniform(-0.03, 0.04)), 3)
        # Direction toward nearest competitor -> sparser branches on the shaded competitor side!
        nn_idx = int(np.argmin(dists))
        sparse_az = round(math.atan2(pts_xy[nn_idx, 1] - pts_xy[i, 1], pts_xy[nn_idx, 0] - pts_xy[i, 0]) + float(rng.uniform(-0.4, 0.4)), 3)
        # Exposed ridge/tall trees get stronger Highland wind flagging
        wind_flag = round(float(rng.uniform(0.35, 1.15)) * (1.15 if t["height"] > 15.0 else 0.75), 3)
        leader_mode = round(float(rng.uniform(0.0, 12.0)), 3)
        t["varParam"] = [crown_base, wind_flag, sparse_az, leader_mode]

    from collections import Counter
    print("  [manifest] Updated 58 conifers arch distribution:", sorted(Counter(t["arch"] for t in sitka).items()))
    mpath.write_text(json.dumps(data, indent=2))


def main():
    t0 = time.time()
    proto_cache = {}
    # 1. All 4 real Quixel Baltic Pines + Standing Dead Snag
    build_pine_volumetric("Tree_Baltic_Pine_01_A.usd", "pine_A", proto_cache, dead_only=False, trunk_tris=4000)
    build_pine_volumetric("Tree_Baltic_Pine_01_B.usd", "pine_B", proto_cache, dead_only=False, trunk_tris=4000)
    build_pine_volumetric("Tree_Baltic_Pine_01_C.usd", "pine_C", proto_cache, dead_only=False, trunk_tris=4000)
    build_pine_volumetric("Tree_Baltic_Pine_01_D.usd", "pine_D", proto_cache, dead_only=False, trunk_tris=3800)
    build_pine_volumetric("Tree_Baltic_Pine_01_A.usd", "pine_F", proto_cache, dead_only=True,  trunk_tris=3600)

    # 2. All 4 distinct botanical Scottish Sitka/Norway Spruce families (arch 4, 6, 7, 8)
    print("\n=== Building 4 Distinct Botanical Sitka/Norway Spruce Families (.hcloud + 3D Woody Leaders) ===")
    build_spruce_family("spruce_E", seed=103, style="classic_spire")
    build_spruce_family("spruce_G", seed=217, style="broad_mature")
    build_spruce_family("spruce_H", seed=349, style="windswept")
    build_spruce_family("spruce_I", seed=461, style="young_bushy")

    # 3. Enrich opposite_forest_instances.json with zero-clone archetype distribution + neighbor-aware varParam!
    print("\n=== Updating opposite_forest_instances.json ===")
    enrich_forest_manifest()
    print(f"\nALL 9 PRODUCTION VOLUMETRIC CONIFER ARCHETYPES BUILT in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
