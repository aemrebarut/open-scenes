#!/usr/bin/env python3
"""Archetype-Aware Graceful Auto-Skeletonizer & Cosserat-Rod Rigger for Quixel Megascans Plants.

Adapts cleanly to every Scottish Highland botanical archetype:
  1. 'fern'        (lady_fern, beech_fern, common_fern, bracken_fern):
       Coincident 3D stem-to-blade welding (1-to-1) + crown-hub root anchors + K=4..12 rods.
  2. 'grass'       (wild_grass, tundra_grass, grass_clumps):
       Per-blade independent Cosserat rods (NO cross-blade welding so wind waves travel organically!)
       + per-blade lowest-Z soil anchors + K=4..5 slender segments.
  3. 'clover'      (clover_varieties):
       Stitches each elevated trifoliate leaf-head 1-to-1 onto its grounded petiole tip + K=3..4 rods.
  4. 'woody_shrub' (blackberry_bramble, english_ivy, bog_bilberry, lingonberry, bilberry, dwarf_birch):
       Tier 1 = grounded woody main stems/canes (stiff lignified EI, lowest-Z anchors);
       Tier 2 = secondary woody sub-branches jointed to Tier-1 Darboux frames;
       Tiny individual leaves (< 0.08m) = directly bound to their exact parent woody branch node's
       Darboux frame (0.000 mm rest error, zero floating leaves, compact GPU rod count!).

Exports GPU-ready `.qrig` v2 binaries + `manifest.json` for our 240 Hz WebGPU Newton-Euler solver.
"""
import heapq
import json
import math
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
QUIXEL_DIR = ROOT / "scenes/03-forest-house/quixel_refs"
OUT_DIR = ROOT / "scenes/03-forest-house/botany_v2/quixel_rigged"


def read_gltf_accessor(gltf: dict, bdata: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    n = acc["count"]
    tmap = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    cmap = {
        5120: np.int8, 5121: np.uint8, 5122: np.int16,
        5123: np.uint16, 5125: np.uint32, 5126: np.float32,
    }
    dt = cmap[acc["componentType"]]
    k = tmap[acc["type"]]
    elem_sz = np.dtype(dt).itemsize * k
    stride = bv.get("byteStride", elem_sz)
    if stride == elem_sz:
        arr = np.frombuffer(bdata, dtype=dt, count=n * k, offset=off).reshape(n, k)
    else:
        arr = np.zeros((n, k), dtype=dt)
        for i in range(n):
            arr[i] = np.frombuffer(bdata, dtype=dt, count=k, offset=off + i * stride)
    return arr.copy()


def normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def mat3_to_quat(t: np.ndarray, b: np.ndarray, n: np.ndarray) -> np.ndarray:
    m = np.column_stack([t, b, n])
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-12
    return q


def quat_rotate_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = -q[0], -q[1], -q[2], q[3]
    uv = np.cross(np.array([qx, qy, qz]), v)
    uuv = np.cross(np.array([qx, qy, qz]), uv)
    return v + 2.0 * (qw * uv + uuv)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = q[0], q[1], q[2], q[3]
    uv = np.cross(np.array([qx, qy, qz]), v)
    uuv = np.cross(np.array([qx, qy, qz]), uv)
    return v + 2.0 * (qw * uv + uuv)


def compute_vertex_normals_and_areas(pos: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nrm = np.zeros_like(pos, dtype=np.float64)
    v_area = np.zeros(len(pos), dtype=np.float64)
    p0 = pos[tris[:, 0]]
    p1 = pos[tris[:, 1]]
    p2 = pos[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fa = 0.5 * np.linalg.norm(fn, axis=1)
    for k in range(3):
        np.add.at(nrm, tris[:, k], fn)
        np.add.at(v_area, tris[:, k], fa / 3.0)
    lens = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(lens > 1e-10, nrm / np.maximum(lens, 1e-10), np.array([[0.0, 0.0, 1.0]]))
    return nrm, v_area


def dijkstra_from(root_v: int, adj: list) -> dict:
    gdist = {root_v: 0.0}
    pq = [(0.0, root_v)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > gdist.get(u, 1e18):
            continue
        for nb, w in adj[u]:
            nd = d + w
            if nd < gdist.get(nb, 1e18):
                gdist[nb] = nd
                heapq.heappush(pq, (nd, nb))
    return gdist


def find_components(n_verts: int, adj_dict: list) -> list[np.ndarray]:
    cid_arr = np.full(n_verts, -1, dtype=np.int32)
    out = []
    for v0 in range(n_verts):
        if cid_arr[v0] >= 0:
            continue
        cid = len(out)
        st = [v0]
        cid_arr[v0] = cid
        vs = []
        while st:
            u = st.pop()
            vs.append(u)
            for nb in adj_dict[u]:
                if cid_arr[nb] < 0:
                    cid_arr[nb] = cid
                    st.append(nb)
        out.append(np.array(vs, dtype=np.int32))
    return out


def rig_quixel_pack(pack_name: str, gltf_rel: str, mesh_index: int = 0, archetype: str = "fern") -> dict:
    pack_dir = QUIXEL_DIR / pack_name
    gltf_path = pack_dir / gltf_rel
    gltf = json.loads(gltf_path.read_text())
    bdata = (gltf_path.parent / gltf["buffers"][0]["uri"]).read_bytes()

    mesh = gltf["meshes"][mesh_index]
    prim = mesh["primitives"][0]

    raw_pos = read_gltf_accessor(gltf, bdata, prim["attributes"]["POSITION"]).astype(np.float64)
    uv = read_gltf_accessor(gltf, bdata, prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    tris = read_gltf_accessor(gltf, bdata, prim["indices"]).astype(np.uint32).reshape(-1, 3)

    # Proper +180 deg rotation around X + cm->m scaling (det=+1 preserves winding, Z is UP in meters!)
    pos = np.column_stack([raw_pos[:, 0], -raw_pos[:, 1], -raw_pos[:, 2]]) * 0.01
    z_floor = float(np.percentile(pos[:, 2], 1.0))
    pos[:, 2] -= z_floor

    n_verts = len(pos)
    n_tris = len(tris)
    v_nrm, v_area = compute_vertex_normals_and_areas(pos, tris)

    # 1. Mesh adjacency & raw connected components
    adj_dict = [{} for _ in range(n_verts)]
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            w = float(np.linalg.norm(pos[u] - pos[v]))
            if v not in adj_dict[u] or w < adj_dict[u][v]:
                adj_dict[u][v] = w
                adj_dict[v][u] = w

    raw_comps = find_components(n_verts, adj_dict)
    low_mask = pos[:, 2] <= np.percentile(pos[:, 2], 15.0)
    crown_xy = np.median(pos[low_mask, :2], axis=0) if low_mask.any() else np.zeros(2)

    stitched_pairs = 0
    if archetype == "fern":
        # Coincident 3D stem-to-blade welding (keeps unwelded 3D rachis tubes locked inside their blades!)
        comp_areas = [float(v_area[vs].sum()) for vs in raw_comps]
        comp_bboxes = [(pos[vs].min(axis=0), pos[vs].max(axis=0)) for vs in raw_comps]
        order = sorted(range(len(raw_comps)), key=lambda i: comp_areas[i])
        for i in order:
            vs_i = raw_comps[i]
            p_i = pos[vs_i]
            r_i = np.hypot(p_i[:, 0] - crown_xy[0], p_i[:, 1] - crown_xy[1])
            idx_probe = np.nonzero((r_i > 0.12) | (p_i[:, 2] > 0.14))[0]
            if len(idx_probe) < 3:
                continue
            if len(idx_probe) > 64:
                idx_probe = idx_probe[np.linspace(0, len(idx_probe) - 1, 64, dtype=int)]
            pts_i = p_i[idx_probe]
            bmin_i, bmax_i = comp_bboxes[i]

            best_j, best_frac, best_links = -1, 0.0, None
            for j in range(len(raw_comps)):
                if j == i or comp_areas[j] <= comp_areas[i] * 1.15:
                    continue
                bmin_j, bmax_j = comp_bboxes[j]
                if np.any(bmin_i > bmax_j + 0.025) or np.any(bmax_i < bmin_j - 0.025):
                    continue
                vs_j = raw_comps[j]
                d2 = ((pts_i[:, None, :] - pos[vs_j][None, :, :]) ** 2).sum(axis=-1)
                min_d = np.sqrt(d2.min(axis=1))
                near = min_d < 0.018
                frac = float(near.mean())
                if frac >= 0.45 and int(near.sum()) >= 3 and frac > best_frac:
                    best_frac = frac
                    best_j = j
                    nj = d2.argmin(axis=1)
                    best_links = [(int(vs_i[idx_probe[k]]), int(vs_j[nj[k]]), float(min_d[k])) for k in np.nonzero(near)[0]]

            if best_j >= 0 and best_links:
                for u, v, w in best_links:
                    w_eff = max(w, 1e-4)
                    if v not in adj_dict[u] or w_eff < adj_dict[u][v]:
                        adj_dict[u][v] = w_eff
                        adj_dict[v][u] = w_eff
                stitched_pairs += 1

    elif archetype == "clover":
        # Stitch each elevated trifoliate clover head 1-to-1 onto its grounded petiole top!
        grounded_ids = [i for i, vs in enumerate(raw_comps) if float(pos[vs, 2].min()) <= 0.035]
        elevated_ids = [i for i, vs in enumerate(raw_comps) if float(pos[vs, 2].min()) > 0.035]
        if grounded_ids and elevated_ids:
            # Top vertex of each grounded petiole
            g_top_v = [int(raw_comps[i][int(np.argmax(pos[raw_comps[i], 2]))]) for i in grounded_ids]
            g_top_p = pos[g_top_v]
            for ei in elevated_ids:
                vs_e = raw_comps[ei]
                e_bot_v = int(vs_e[int(np.argmin(pos[vs_e, 2]))])
                d2 = ((g_top_p - pos[e_bot_v][None, :]) ** 2).sum(axis=-1)
                bi = int(np.argmin(d2))
                if math.sqrt(float(d2[bi])) < 0.045:
                    u, v = e_bot_v, g_top_v[bi]
                    w_eff = max(math.sqrt(float(d2[bi])), 1e-4)
                    adj_dict[u][v] = w_eff
                    adj_dict[v][u] = w_eff
                    stitched_pairs += 1

    adj = [list(d.items()) for d in adj_dict]
    comps = find_components(n_verts, adj_dict)

    # 2. Classify components by archetype into:
    #    - tier1_comps: grounded primary stems/fronds/blades
    #    - tier2_comps: secondary branches/sub-pinnae (get their own Cosserat sub-chain jointed to Tier 1)
    #    - leaf_comps:  tiny individual woody-shrub leaves (< 0.08m) bound directly to nearest parent rod node!
    tier1_comps, tier2_comps, leaf_comps = [], [], []
    for cid, c_verts in enumerate(comps):
        c_pos = pos[c_verts]
        min_z = float(c_pos[:, 2].min())
        span = float(np.linalg.norm(c_pos.max(axis=0) - c_pos.min(axis=0)))

        if archetype == "fern":
            r_crown = np.hypot(c_pos[:, 0] - crown_xy[0], c_pos[:, 1] - crown_xy[1])
            root_v = int(c_verts[int(np.argmin(1.65 * r_crown + 1.0 * np.maximum(0.0, c_pos[:, 2])))])
        else:
            # Grasses, clover, woody shrubs: each stem/blade has its own ground root at its lowest Z!
            root_v = int(c_verts[int(np.argmin(c_pos[:, 2]))])

        gd_map = dijkstra_from(root_v, adj)
        gd = np.array([gd_map.get(int(v), 0.0) for v in c_verts], dtype=np.float64)
        L_geo = float(gd.max())
        root_z = float(pos[root_v, 2])
        cs = {
            "cid": cid, "verts": c_verts, "root_v": root_v, "gd": gd,
            "L_geo": L_geo, "root_z": root_z, "min_z": min_z, "span": span,
        }

        if archetype in ("grass", "clover"):
            if min_z <= 0.08:
                tier1_comps.append(cs)
            else:
                leaf_comps.append(cs)
        elif archetype == "woody_shrub":
            if (min_z <= 0.075 and span >= 0.09) or (min_z <= 0.03 and span >= 0.05):
                tier1_comps.append(cs)
            elif span >= 0.14 and len(c_verts) >= 16:
                tier2_comps.append(cs)
            else:
                leaf_comps.append(cs)
        else:  # fern
            if (root_z <= 0.16 and L_geo >= 0.18) or (min_z <= 0.05 and L_geo >= 0.12):
                tier1_comps.append(cs)
            else:
                tier2_comps.append(cs)

    if not tier1_comps:
        # Fallback: promote longest components to Tier 1
        all_c = sorted(tier2_comps + leaf_comps, key=lambda c: -c["span"])
        tier1_comps = all_c[:max(1, min(12, len(all_c)))]
        rem = all_c[len(tier1_comps):]
        tier2_comps = []
        leaf_comps = rem

    rod_nodes = []
    chains_meta = []  # (start, count, tier, role) where role: 0=main, 1=sub-branch, 2=lateral pinna rib

    skin_i0 = np.zeros(n_verts, dtype=np.uint32)
    skin_i1 = np.zeros(n_verts, dtype=np.uint32)
    skin_i2 = np.zeros(n_verts, dtype=np.uint32)
    skin_i3 = np.zeros(n_verts, dtype=np.uint32)
    skin_w0 = np.ones(n_verts, dtype=np.float32)
    skin_w1 = np.zeros(n_verts, dtype=np.float32)
    skin_w2 = np.zeros(n_verts, dtype=np.float32)
    skin_w3 = np.zeros(n_verts, dtype=np.float32)
    skin_lat = np.zeros(n_verts, dtype=np.float32)
    skin_loc0 = np.zeros((n_verts, 3), dtype=np.float32)
    skin_loc1 = np.zeros((n_verts, 3), dtype=np.float32)
    skin_loc2 = np.zeros((n_verts, 3), dtype=np.float32)
    skin_loc3 = np.zeros((n_verts, 3), dtype=np.float32)

    max_recon_err = 0.0
    n_pinna_chains = 0
    PINNA_SWEEP_RAD = math.radians(35.0)
    TAN_PINNA_SWEEP = math.tan(PINNA_SWEEP_RAD)

    def build_chain(cs: dict, tier: int, parent_rod_idx: int = -1, attach_local: np.ndarray | None = None):
        nonlocal max_recon_err, n_pinna_chains
        c_verts = cs["verts"]
        c_pos = pos[c_verts]
        root_v = cs["root_v"]
        gd = cs["gd"]
        L_geo = cs["L_geo"]

        if archetype == "grass":
            K = int(np.clip(round(L_geo / 0.065) + 1, 3, 6)) if len(c_verts) >= 6 else 2
        elif archetype == "clover":
            K = int(np.clip(round(L_geo / 0.045) + 1, 3, 5)) if len(c_verts) >= 5 else 2
        elif archetype == "woody_shrub":
            if tier == 2:
                K = int(np.clip(round(L_geo / 0.085) + 1, 3, 6))
            else:
                K = int(np.clip(round(L_geo / 0.095) + 1, 4, 10))
        else:  # fern
            if L_geo < 0.06 or len(c_verts) < 6:
                K = 2
            elif tier == 2:
                K = int(np.clip(round(L_geo / 0.065) + 1, 2, 6))
            else:
                K = int(np.clip(round(L_geo / 0.075) + 1, 4, 12))

        p_chain = np.zeros((K, 3), dtype=np.float64)
        n_chain = np.zeros((K, 3), dtype=np.float64)
        area_chain = np.zeros(K, dtype=np.float64)
        width_chain = np.zeros(K, dtype=np.float64)

        p_chain[0] = pos[root_v]
        if K == 2:
            tip_v = int(c_verts[int(np.argmax(gd))])
            p_chain[1] = pos[tip_v] if tip_v != root_v else pos[root_v] + np.array([0.0, 0.0, 0.02])
        else:
            s_bins = np.linspace(0.0, L_geo, K)
            sig = max(L_geo / (K - 1) * 0.72, 0.010)
            for k in range(1, K):
                w = np.exp(-0.5 * ((gd - s_bins[k]) / sig) ** 2)
                if k == K - 1:
                    w *= (gd >= L_geo * 0.88).astype(np.float64) + 0.05
                w_sum = float(w.sum())
                p_chain[k] = (c_pos * w[:, None]).sum(axis=0) / w_sum if w_sum > 1e-9 else p_chain[k - 1] + np.array([0.0, 0.0, 0.02])
            for _ in range(2):
                p_new = p_chain.copy()
                for k in range(1, K - 1):
                    p_new[k] = 0.22 * p_chain[k - 1] + 0.56 * p_chain[k] + 0.22 * p_chain[k + 1]
                p_chain = p_new

        for k in range(1, K):
            if np.linalg.norm(p_chain[k] - p_chain[k - 1]) < 1e-4:
                p_chain[k] = p_chain[k - 1] + np.array([0.0, 0.0, 0.01])

        t_chain = np.zeros((K, 3), dtype=np.float64)
        b_chain = np.zeros((K, 3), dtype=np.float64)
        q_chain = np.zeros((K, 4), dtype=np.float64)
        for k in range(K):
            if k == 0:
                t_chain[k] = normalize(p_chain[1] - p_chain[0])
            elif k == K - 1:
                t_chain[k] = normalize(p_chain[K - 1] - p_chain[K - 2])
            else:
                t_chain[k] = normalize(p_chain[k + 1] - p_chain[k - 1])

        u_vals = np.clip(gd / max(L_geo, 1e-5), 0.0, 1.0) * (K - 1)
        for vi_loc, v_idx in enumerate(c_verts):
            k_near = int(np.clip(round(u_vals[vi_loc]), 0, K - 1))
            area_chain[k_near] += v_area[v_idx]
            vn = v_nrm[v_idx]
            if vn[2] < 0.0:
                vn = -vn
            n_chain[k_near] += vn * max(v_area[v_idx], 1e-6)

        prev_n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        for k in range(K):
            t = t_chain[k]
            n_cand = n_chain[k]
            if np.linalg.norm(n_cand) < 1e-6:
                n_cand = prev_n
            else:
                n_cand = normalize(n_cand)
                if k > 0 and float(np.dot(n_cand, prev_n)) < 0.0:
                    n_cand = -n_cand
            n_orth = n_cand - float(np.dot(n_cand, t)) * t
            if np.linalg.norm(n_orth) < 1e-4:
                ref = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                n_orth = ref - float(np.dot(ref, t)) * t
            n_orth = normalize(n_orth)
            b_orth = normalize(np.cross(n_orth, t))
            n_orth = normalize(np.cross(t, b_orth))
            n_chain[k] = n_orth
            b_chain[k] = b_orth
            q_chain[k] = mat3_to_quat(t, b_orth, n_orth)
            prev_n = n_orth

        for vi_loc, v_idx in enumerate(c_verts):
            k_near = int(np.clip(round(u_vals[vi_loc]), 0, K - 1))
            lat = abs(float(np.dot(pos[v_idx] - p_chain[k_near], b_chain[k_near])))
            if lat > width_chain[k_near]:
                width_chain[k_near] = lat

        base_node_idx = len(rod_nodes)
        role = 0 if tier == 1 else 1
        chains_meta.append((base_node_idx, K, tier, role))

        for k in range(K):
            s = k / max(K - 1, 1)
            seg_len = float(np.linalg.norm(p_chain[k] - p_chain[k - 1])) if k > 0 else 0.0
            if k == 0:
                rest_dir_local = attach_local.copy() if (parent_rod_idx >= 0 and attach_local is not None) else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                rest_dir_local = quat_rotate_inv(q_chain[k - 1], normalize(p_chain[k] - p_chain[k - 1]))

            density = 0.32 if archetype == "woody_shrub" else (0.14 if archetype in ("grass", "clover") else 0.22)
            line_dens = 0.028 if archetype == "woody_shrub" else (0.004 if archetype in ("grass", "clover") else 0.016)
            m_node = max(0.00006, area_chain[k] * density + seg_len * line_dens)
            inv_mass = 0.0 if k == 0 else (1.0 / m_node)

            r_taper = max(0.26, 1.0 - 0.68 * (s ** 0.90))
            L_eff = max(0.20, L_geo)
            omega_base = (15.0 if archetype == "woody_shrub" else 11.5) / (L_eff ** 0.55)
            bend_compliance = float(np.clip((1.0 / (m_node * omega_base * omega_base)) * (0.28 / (r_taper ** 2.6)), 0.010, 6.5))
            sail_area = float(max(area_chain[k], seg_len * 0.010, 0.0005))
            parent_idx = parent_rod_idx if k == 0 else (base_node_idx + k - 1)

            rod_nodes.append({
                "pos": p_chain[k].astype(np.float32),
                "quat": q_chain[k].astype(np.float32),
                "rest_dir_local": rest_dir_local.astype(np.float32),
                "parent": int(parent_idx),
                "rest_len": float(seg_len),
                "inv_mass": float(inv_mass),
                "bend_compliance": float(bend_compliance),
                "sail_area": float(sail_area),
                "wing_width": float(max(width_chain[k], 0.01)),
            })

        # Multi-Axis Lateral Tier-2 Pinna Ribs for wide, well-tessellated fern fronds!
        # Spawns paired Left & Right swept-forward Cosserat pinna rods anchored to each leafy rachis node,
        # and skins blade vertices with smooth 4-node bilinear Darboux blending (0.000 mm rest error & zero tearing!).
        use_pinna_ribs = (
            archetype == "fern"
            and tier == 1
            and K >= 6
            and len(c_verts) >= 80
            and float(width_chain.max()) >= 0.085
        )

        pinna_sides = {1: [], -1: []}  # side (+1=left, -1=right) -> list of pinna dicts sorted by s_root
        v_s_arc = np.zeros(len(c_verts), dtype=np.float64)
        v_y_lat = np.zeros(len(c_verts), dtype=np.float64)
        s_node = np.zeros(K, dtype=np.float64)
        for k in range(1, K):
            s_node[k] = s_node[k - 1] + float(np.linalg.norm(p_chain[k] - p_chain[k - 1]))

        if use_pinna_ribs:
            # Compute smooth rachis arc-coordinate s_v and signed lateral offset y_v for every vertex on this frond
            for vi_loc, v_idx in enumerate(c_verts):
                u = float(u_vals[vi_loc])
                i0_l = min(int(math.floor(u)), K - 1)
                i1_l = min(i0_l + 1, K - 1)
                fr = u - i0_l
                p_ref = (1.0 - fr) * p_chain[i0_l] + fr * p_chain[i1_l]
                t_ref = normalize((1.0 - fr) * t_chain[i0_l] + fr * t_chain[i1_l])
                b_ref = normalize((1.0 - fr) * b_chain[i0_l] + fr * b_chain[i1_l])
                d_vec = pos[v_idx] - p_ref
                v_s_arc[vi_loc] = (1.0 - fr) * s_node[i0_l] + fr * s_node[i1_l] + float(np.dot(d_vec, t_ref))
                v_y_lat[vi_loc] = float(np.dot(d_vec, b_ref))

            v_s_root = v_s_arc - np.abs(v_y_lat) * TAN_PINNA_SWEEP
            avg_seg = float(s_node[-1] / max(K - 1, 1))

            for side in (1, -1):
                side_mask = (v_y_lat * side) > 0.008
                for k in range(1, K - 1):
                    # Corridor of vertices whose swept pinna axis originates near rachis node k
                    corr = side_mask & (np.abs(v_s_root - s_node[k]) <= avg_seg * 0.58)
                    if int(corr.sum()) < 4:
                        continue
                    lat_vals = np.abs(v_y_lat[corr])
                    r_max = float(np.percentile(lat_vals, 88.0))
                    if r_max < 0.045:
                        continue

                    # Build P-node surface-hugging lateral pinna rod starting cleanly at rachis node k!
                    P = 4 if r_max >= 0.095 else 3
                    p_pin = np.zeros((P, 3), dtype=np.float64)
                    n_pin = np.zeros((P, 3), dtype=np.float64)
                    a_pin = np.zeros(P, dtype=np.float64)
                    p_pin[0] = p_chain[k]
                    n_pin[0] = n_chain[k]

                    # Expected biological swept outward direction in world space (used as fallback & gentle regularizer)
                    dir_hint = normalize(
                        side * b_chain[k] * math.cos(PINNA_SWEEP_RAD)
                        + t_chain[k] * math.sin(PINNA_SWEEP_RAD)
                    )
                    corr_idx = np.nonzero(corr)[0]
                    corr_vids = c_verts[corr_idx]
                    corr_pos = pos[corr_vids]
                    corr_lat = np.abs(v_y_lat[corr_idx])
                    corr_ds = np.abs(v_s_root[corr_idx] - s_node[k])
                    sig_r = max(r_max / (P - 1) * 0.55, 0.012)
                    sig_s = max(avg_seg * 0.55, 0.018)

                    for m in range(1, P):
                        r_tgt = r_max * (m / (P - 1))
                        w = np.exp(-0.5 * ((corr_lat - r_tgt) / sig_r) ** 2 - 0.5 * (corr_ds / sig_s) ** 2)
                        w_sum = float(w.sum())
                        if w_sum > 1e-6:
                            p_est = (corr_pos * w[:, None]).sum(axis=0) / w_sum
                            # Project gently so pinna stays strictly progressive outward (no backtracking)
                            if float(np.dot(p_est - p_pin[m - 1], dir_hint)) < 0.010:
                                p_est = p_pin[m - 1] + dir_hint * (r_max / (P - 1))
                            p_pin[m] = p_est
                            n_est = (v_nrm[corr_vids] * w[:, None]).sum(axis=0)
                            if np.linalg.norm(n_est) > 1e-6:
                                n_est = normalize(n_est)
                                if float(np.dot(n_est, n_chain[k])) < 0.0:
                                    n_est = -n_est
                                n_pin[m] = n_est
                            else:
                                n_pin[m] = n_pin[m - 1]
                        else:
                            p_pin[m] = p_pin[m - 1] + dir_hint * (r_max / (P - 1))
                            n_pin[m] = n_pin[m - 1]

                    # Assign real leaf surface area along the pinna rod segments
                    # Split area cleanly among pins along this side
                    for ci_loc, g_vid in enumerate(corr_vids):
                        m_bin = int(np.clip(round((corr_lat[ci_loc] / max(r_max, 1e-4)) * (P - 1)), 0, P - 1))
                        # Divide by ~1.7 because corridors overlap slightly with neighbors
                        a_pin[m_bin] += v_area[g_vid] * 0.60

                    # Build Darboux frames along pinna rod (x = along pinna, z = leaf normal, y = in-plane cross)
                    t_pin = np.zeros((P, 3), dtype=np.float64)
                    q_pin = np.zeros((P, 4), dtype=np.float64)
                    for m in range(P):
                        if m == 0:
                            t_pin[m] = normalize(p_pin[1] - p_pin[0])
                        elif m == P - 1:
                            t_pin[m] = normalize(p_pin[P - 1] - p_pin[P - 2])
                        else:
                            t_pin[m] = normalize(p_pin[m + 1] - p_pin[m - 1])
                        n_o = n_pin[m] - float(np.dot(n_pin[m], t_pin[m])) * t_pin[m]
                        if np.linalg.norm(n_o) < 1e-4:
                            n_o = n_chain[k] - float(np.dot(n_chain[k], t_pin[m])) * t_pin[m]
                        n_o = normalize(n_o)
                        b_o = normalize(np.cross(n_o, t_pin[m]))
                        n_o = normalize(np.cross(t_pin[m], b_o))
                        q_pin[m] = mat3_to_quat(t_pin[m], b_o, n_o)

                    pin_base_idx = len(rod_nodes)
                    chains_meta.append((pin_base_idx, P, 2, 2))  # tier=2, role=2 (lateral pinna rib!)
                    n_pinna_chains += 1

                    # Pinna root attaches at (0,0,0) in parent rachis node k's frame -> ZERO gap at rachis!
                    parent_rachis_idx = base_node_idx + k
                    for m in range(P):
                        seg_len = float(np.linalg.norm(p_pin[m] - p_pin[m - 1])) if m > 0 else 0.0
                        if m == 0:
                            rest_dir_local = np.zeros(3, dtype=np.float64)
                        else:
                            rest_dir_local = quat_rotate_inv(q_pin[m - 1], normalize(p_pin[m] - p_pin[m - 1]))

                        # Real lateral pinna mass & sail area (lighter than main rachis, crisp natural frequency)
                        m_node = max(0.00005, a_pin[m] * 0.18 + seg_len * 0.005)
                        inv_mass = 0.0 if m == 0 else (1.0 / m_node)
                        sail_area = float(max(a_pin[m], seg_len * 0.018, 0.0004))
                        parent_idx = parent_rachis_idx if m == 0 else (pin_base_idx + m - 1)

                        rod_nodes.append({
                            "pos": p_pin[m].astype(np.float32),
                            "quat": q_pin[m].astype(np.float32),
                            "rest_dir_local": rest_dir_local.astype(np.float32),
                            "parent": int(parent_idx),
                            "rest_len": float(seg_len),
                            "inv_mass": float(inv_mass),
                            "bend_compliance": 0.15,
                            "sail_area": float(sail_area),
                            "wing_width": float(max(avg_seg * 0.45, 0.02)),
                        })

                    # Arc lengths along this pinna rod for smooth parametric projection
                    r_pin_s = np.zeros(P, dtype=np.float64)
                    for m in range(1, P):
                        r_pin_s[m] = r_pin_s[m - 1] + float(np.linalg.norm(p_pin[m] - p_pin[m - 1]))

                    pinna_sides[side].append({
                        "k": k,
                        "s_root": float(s_node[k]),
                        "base": pin_base_idx,
                        "P": P,
                        "p": p_pin,
                        "q": q_pin,
                        "r_s": r_pin_s,
                        "L": float(r_pin_s[-1]),
                    })

        def project_on_pinna(pt: np.ndarray, pin: dict):
            P = pin["P"]
            p_arr = pin["p"]
            best_d2 = 1e18
            best_u = 0.0
            for m in range(P - 1):
                ab = p_arr[m + 1] - p_arr[m]
                ab2 = float(np.dot(ab, ab))
                t_seg = float(np.clip(np.dot(pt - p_arr[m], ab) / max(ab2, 1e-9), 0.0, 1.0))
                proj = p_arr[m] + t_seg * ab
                d2 = float(np.dot(pt - proj, pt - proj))
                if d2 < best_d2:
                    best_d2 = d2
                    best_u = m + t_seg
            m0 = min(int(math.floor(best_u)), P - 1)
            m1 = min(m0 + 1, P - 1)
            fr = best_u - m0
            wm = fr * fr * (3.0 - 2.0 * fr) if m0 != m1 else 0.0
            return pin["base"] + m0, pin["base"] + m1, wm, pin["p"][m0], pin["q"][m0], pin["p"][m1], pin["q"][m1]

        for vi_loc, v_idx in enumerate(c_verts):
            side = 1 if v_y_lat[vi_loc] >= 0.0 else -1
            side_pins = pinna_sides[side] if use_pinna_ribs else []
            abs_y = abs(v_y_lat[vi_loc])

            # Check if this vertex sits on a lateral pinna wing (not the bare central stipe/rachis)
            if use_pinna_ribs and side_pins and abs_y > 0.006:
                sr = v_s_root[vi_loc]
                # Find bracketing pinna rods along s_root on this same side
                if sr <= side_pins[0]["s_root"]:
                    pA = pB = side_pins[0]
                    w_cross = 0.0
                elif sr >= side_pins[-1]["s_root"]:
                    pA = pB = side_pins[-1]
                    w_cross = 0.0
                else:
                    idx_hi = 1
                    while idx_hi < len(side_pins) - 1 and side_pins[idx_hi]["s_root"] < sr:
                        idx_hi += 1
                    pA = side_pins[idx_hi - 1]
                    pB = side_pins[idx_hi]
                    fc = float(np.clip((sr - pA["s_root"]) / max(pB["s_root"] - pA["s_root"], 1e-5), 0.0, 1.0))
                    w_cross = fc * fc * (3.0 - 2.0 * fc)

                a0, a1, wa, pa0, qa0, pa1, qa1 = project_on_pinna(pos[v_idx], pA)
                b0, b1, wb, pb0, qb0, pb1, qb1 = project_on_pinna(pos[v_idx], pB)

                w0 = (1.0 - w_cross) * (1.0 - wa)
                w1 = (1.0 - w_cross) * wa
                w2 = w_cross * (1.0 - wb)
                w3 = w_cross * wb

                l0 = quat_rotate_inv(qa0, pos[v_idx] - pa0)
                l1 = quat_rotate_inv(qa1, pos[v_idx] - pa1)
                l2 = quat_rotate_inv(qb0, pos[v_idx] - pb0)
                l3 = quat_rotate_inv(qb1, pos[v_idx] - pb1)

                rec = (
                    w0 * (pa0 + quat_rotate(qa0, l0))
                    + w1 * (pa1 + quat_rotate(qa1, l1))
                    + w2 * (pb0 + quat_rotate(qb0, l2))
                    + w3 * (pb1 + quat_rotate(qb1, l3))
                )
                err = float(np.linalg.norm(rec - pos[v_idx]))
                if err > max_recon_err:
                    max_recon_err = err

                skin_i0[v_idx] = a0
                skin_i1[v_idx] = a1
                skin_i2[v_idx] = b0
                skin_i3[v_idx] = b1
                skin_w0[v_idx] = w0
                skin_w1[v_idx] = w1
                skin_w2[v_idx] = w2
                skin_w3[v_idx] = w3
                skin_lat[v_idx] = 0.0  # Real 3D Tier-2 pinna rods handle full lateral bend/curl/sweep!
                skin_loc0[v_idx] = l0.astype(np.float32)
                skin_loc1[v_idx] = l1.astype(np.float32)
                skin_loc2[v_idx] = l2.astype(np.float32)
                skin_loc3[v_idx] = l3.astype(np.float32)
                continue

            u = float(u_vals[vi_loc])
            i0_loc = min(int(math.floor(u)), K - 1)
            i1_loc = min(i0_loc + 1, K - 1)
            frac = u - i0_loc
            w1 = frac * frac * (3.0 - 2.0 * frac) if i0_loc != i1_loc else 0.0
            w0 = 1.0 - w1

            l0 = quat_rotate_inv(q_chain[i0_loc], pos[v_idx] - p_chain[i0_loc])
            l1 = quat_rotate_inv(q_chain[i1_loc], pos[v_idx] - p_chain[i1_loc])

            rec = w0 * (p_chain[i0_loc] + quat_rotate(q_chain[i0_loc], l0)) + w1 * (p_chain[i1_loc] + quat_rotate(q_chain[i1_loc], l1))
            err = float(np.linalg.norm(rec - pos[v_idx]))
            if err > max_recon_err:
                max_recon_err = err

            w_ref = max(width_chain[i0_loc], 0.015)
            lat_f = 0.0 if use_pinna_ribs else float(np.clip(abs(l0[1]) / w_ref, 0.0, 1.0))

            skin_i0[v_idx] = base_node_idx + i0_loc
            skin_i1[v_idx] = base_node_idx + i1_loc
            skin_i2[v_idx] = base_node_idx + i0_loc
            skin_i3[v_idx] = base_node_idx + i1_loc
            skin_w0[v_idx] = w0
            skin_w1[v_idx] = w1
            skin_w2[v_idx] = 0.0
            skin_w3[v_idx] = 0.0
            skin_lat[v_idx] = lat_f
            skin_loc0[v_idx] = l0.astype(np.float32)
            skin_loc1[v_idx] = l1.astype(np.float32)
            skin_loc2[v_idx] = l0.astype(np.float32)
            skin_loc3[v_idx] = l1.astype(np.float32)

    # Build ALL Tier-1 chains (plus any lateral Tier-2 pinna ribs for wide fronds)
    for cs in tier1_comps:
        build_chain(cs, tier=1, parent_rod_idx=-1, attach_local=None)

    # Build detached Tier-2 chains jointed to their closest Tier-1 rod node
    t1_node_ids = []
    for st, cnt, tr, _role in chains_meta:
        if tr == 1:
            t1_node_ids.extend(range(st, st + cnt))
    t1_pos = np.array([rod_nodes[idx]["pos"] for idx in t1_node_ids], dtype=np.float64)
    t1_quat = np.array([rod_nodes[idx]["quat"] for idx in t1_node_ids], dtype=np.float64)

    for cs in tier2_comps:
        c_verts = cs["verts"]
        c_pos = pos[c_verts]
        d2 = ((c_pos[:, None, :] - t1_pos[None, :, :]) ** 2).sum(axis=-1)
        vi_best, loc_best = divmod(int(np.argmin(d2)), len(t1_node_ids))
        p_node_idx = t1_node_ids[loc_best]
        new_root_v = int(c_verts[vi_best])
        gd_map = dijkstra_from(new_root_v, adj)
        cs["root_v"] = new_root_v
        cs["gd"] = np.array([gd_map.get(int(v), 0.0) for v in c_verts], dtype=np.float64)
        cs["L_geo"] = float(cs["gd"].max())
        attach_local = quat_rotate_inv(t1_quat[loc_best], pos[new_root_v] - t1_pos[loc_best])
        build_chain(cs, tier=2, parent_rod_idx=p_node_idx, attach_local=attach_local)

    # Bind tiny individual leaves (`leaf_comps`) directly to their nearest Tier-1/Tier-2 woody rod node's Darboux frame!
    # Also add each leaf's real aerodynamic surface area onto its host branch node so the branch feels the leaf sail!
    all_rod_pos = np.array([nd["pos"] for nd in rod_nodes], dtype=np.float64)
    all_rod_quat = np.array([nd["quat"] for nd in rod_nodes], dtype=np.float64)
    bound_leaves = 0
    for cs in leaf_comps:
        c_verts = cs["verts"]
        centroid = pos[c_verts].mean(axis=0)
        d2 = ((all_rod_pos - centroid[None, :]) ** 2).sum(axis=-1)
        p_idx = int(np.argmin(d2))
        p_pos = all_rod_pos[p_idx]
        p_q = all_rod_quat[p_idx]
        leaf_area = float(v_area[c_verts].sum())
        rod_nodes[p_idx]["sail_area"] += leaf_area
        for v_idx in c_verts:
            l0 = quat_rotate_inv(p_q, pos[v_idx] - p_pos)
            rec = p_pos + quat_rotate(p_q, l0)
            err = float(np.linalg.norm(rec - pos[v_idx]))
            if err > max_recon_err:
                max_recon_err = err
            skin_i0[v_idx] = p_idx
            skin_i1[v_idx] = p_idx
            skin_i2[v_idx] = p_idx
            skin_i3[v_idx] = p_idx
            skin_w0[v_idx] = 1.0
            skin_w1[v_idx] = 0.0
            skin_w2[v_idx] = 0.0
            skin_w3[v_idx] = 0.0
            skin_lat[v_idx] = 0.45  # subtle petiole leaf flutter!
            skin_loc0[v_idx] = l0.astype(np.float32)
            skin_loc1[v_idx] = l0.astype(np.float32)
            skin_loc2[v_idx] = l0.astype(np.float32)
            skin_loc3[v_idx] = l0.astype(np.float32)
        bound_leaves += 1

    # 3. Export `.qrig` v3 binary (96-byte 4-node bilinear RigVert + Chain role metadata!)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_qrig = OUT_DIR / f"{pack_name}.qrig"
    n_nodes = len(rod_nodes)
    n_chains = len(chains_meta)
    n_tier1_total = sum(1 for _, _, tr, _ in chains_meta if tr == 1)
    n_tier2_total = sum(1 for _, _, tr, _ in chains_meta if tr == 2)
    assert n_nodes < 65535, f"Node count {n_nodes} exceeds u16 limit!"

    with open(out_qrig, "wb") as f:
        f.write(struct.pack("<4s7I", b"QRIG", 3, n_verts, n_tris, n_nodes, n_chains, n_tier1_total, n_tier2_total))
        v_buf = bytearray(n_verts * 96)
        for i in range(n_verts):
            p01 = int(skin_i0[i]) | (int(skin_i1[i]) << 16)
            p23 = int(skin_i2[i]) | (int(skin_i3[i]) << 16)
            struct.pack_into(
                "<4f4f4f4f4ff2If", v_buf, i * 96,
                float(skin_loc0[i, 0]), float(skin_loc0[i, 1]), float(skin_loc0[i, 2]), float(skin_w0[i]),
                float(skin_loc1[i, 0]), float(skin_loc1[i, 1]), float(skin_loc1[i, 2]), float(skin_w1[i]),
                float(skin_loc2[i, 0]), float(skin_loc2[i, 1]), float(skin_loc2[i, 2]), float(skin_w2[i]),
                float(skin_loc3[i, 0]), float(skin_loc3[i, 1]), float(skin_loc3[i, 2]), float(skin_lat[i]),
                float(v_nrm[i, 0]), float(v_nrm[i, 1]), float(v_nrm[i, 2]), float(uv[i, 0]),
                float(uv[i, 1]), p01, p23, float(skin_w3[i]),
            )
        f.write(v_buf)
        f.write(tris.astype("<u4").tobytes())
        n_buf = bytearray(n_nodes * 64)
        for i, nd in enumerate(rod_nodes):
            struct.pack_into(
                "<4f4f4fi3f", n_buf, i * 64,
                float(nd["pos"][0]), float(nd["pos"][1]), float(nd["pos"][2]), float(nd["inv_mass"]),
                float(nd["quat"][0]), float(nd["quat"][1]), float(nd["quat"][2]), float(nd["quat"][3]),
                float(nd["rest_dir_local"][0]), float(nd["rest_dir_local"][1]), float(nd["rest_dir_local"][2]), float(nd["rest_len"]),
                int(nd["parent"]), float(nd["bend_compliance"]), float(nd["sail_area"]), float(nd["wing_width"]),
            )
        f.write(n_buf)
        c_buf = bytearray(n_chains * 16)
        for i, (st, cnt, tr, rl) in enumerate(chains_meta):
            struct.pack_into("<4I", c_buf, i * 16, st, cnt, tr, rl)
        f.write(c_buf)

    tex_dir = pack_dir / "Textures"
    b_tex = next(tex_dir.glob("*_4K_B.png")).relative_to(ROOT).as_posix()
    n_tex = next(tex_dir.glob("*_4K_N.png")).relative_to(ROOT).as_posix()
    ort_tex = next(tex_dir.glob("*_4K_ORT.png")).relative_to(ROOT).as_posix()

    info = {
        "pack": pack_name,
        "archetype": archetype,
        "mesh_name": mesh.get("name", pack_name),
        "qrig": out_qrig.relative_to(ROOT).as_posix(),
        "n_verts": n_verts,
        "n_tris": n_tris,
        "n_chains": n_chains,
        "n_tier1_ground_anchors": n_tier1_total,
        "n_tier2_parent_joints": n_tier2_total,
        "n_pinna_ribs": n_pinna_chains,
        "n_bound_leaves": bound_leaves,
        "n_rod_nodes": n_nodes,
        "max_rest_recon_err_mm": round(max_recon_err * 1000.0, 6),
        "bbox_min_m": pos.min(axis=0).round(4).tolist(),
        "bbox_max_m": pos.max(axis=0).round(4).tolist(),
        "textures": {"albedo": b_tex, "normal": n_tex, "ort": ort_tex},
    }
    print(
        f"[QRIG v3] {pack_name:18s} ({archetype:11s}) | tris={n_tris:5d} | raw={len(raw_comps):4d} -> "
        f"T1={n_tier1_total:3d} T2={n_tier2_total:3d} (pinnae={n_pinna_chains:3d}) leaves={bound_leaves:4d} (stitched={stitched_pairs:3d}) | "
        f"nodes={n_nodes:4d} | recon={max_recon_err*1000:.6f}mm",
        flush=True,
    )
    return info


def main():
    packs = [
        # Archetype 1A: Ferns
        ("lady_fern",          "wdvlditia_tier_1.gltf", 0, "fern"),
        ("beech_fern",         "vmkpdbeia_tier_1.gltf", 0, "fern"),
        ("common_fern",        "rhDso_tier_1.gltf",     0, "fern"),
        ("bracken_fern",       "seEoW_tier_1.gltf",     0, "fern"),
        # Archetype 1B: Grasses & Meadow Groundcover
        ("wild_grass",         "vlkhcbxia_tier_1.gltf", 0, "grass"),
        ("tundra_grass",       "wk2oaeyqx_tier_1.gltf", 0, "grass"),
        ("grass_clumps",       "rbdoo_tier_1.gltf",     1, "grass"),   # LOD1 = 3660t (crisp & fast!)
        ("clover_varieties",   "rbpof_tier_1.gltf",     0, "clover"),
        # Archetype 2: Woody Branching Shrubs, Canes & Vines
        ("blackberry_bramble", "vkmofctha_tier_1.gltf", 0, "woody_shrub"),
        ("english_ivy",        "rkEit_tier_1.gltf",     0, "woody_shrub"),
        ("bog_bilberry",       "wkekfjlia_tier_1.gltf", 1, "woody_shrub"),  # LOD1 = 8070t
        ("lingonberry",        "wjhjahlqx_tier_1.gltf", 1, "woody_shrub"),  # LOD1 = 10423t
        ("bilberry",           "wmqlahuqx_tier_1.gltf", 2, "woody_shrub"),  # LOD2 = 6363t
        ("dwarf_birch",        "xblnaabqx_tier_1.gltf", 1, "woody_shrub"),  # LOD1 = 87696t hero shrub!
    ]
    manifest = {}
    for pack, gltf_rel, midx, arch in packs:
        if (QUIXEL_DIR / pack / gltf_rel).exists():
            manifest[pack] = rig_quixel_pack(pack, gltf_rel, midx, archetype=arch)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {OUT_DIR / 'manifest.json'} ({len(manifest)} species)")


if __name__ == "__main__":
    main()
