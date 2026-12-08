#!/usr/bin/env python3
"""Scottish / North Britain Rainy-Landscape Triple-Hybrid Foliage Asset Generator.

Builds real multi-representation 3D assets for live WebGPU benchmarking (`probes/foliage_hybrid/index.html`):
  1. Triangle Meshes + PBR (`meshes.bin`):
     - Wet Scottish dry-stone dyke (multi-course granite/slate fieldstones with deep crevices)
     - Damp roadside slate verge & shallow rain-puddle ditch
     - Overhanging Scots Pine (`Pinus sylvestris`) woody trunk & twisted boughs (hard-surface bark)
     - Clumps of Wet Lady Fern / Bracken (`Athyrium / Pteridium`) — true serrated double-pinnate 3D fronds
       with longitudinal rachis arch, thin-leaf SSS, and per-vertex elastic wind-flex weights
     - Foreground Wet Moorland Tussock Grass (`Molinia`) curved multi-segment PBR blade ribbons
     - Plus an optional Mesh-only Alpha/Geo proxy of Heather & Moss for direct Mesh vs 3DGS A/B comparison!
  2. Relightable Deformable 3D Gaussian Splats (`splats.bin` — ~72,000 anisotropic 3D ellipsoids):
     - Scottish Purple Heather (`Calluna vulgaris`): ~24k micro-floret & dark evergreen twig splats
     - Velvety Emerald Sphagnum Moss Cushions: ~16k fuzzy wet moss fiber splats hugging wall crevices
     - Scots Pine Needle Tufts: ~20k anisotropic blue-green needle cluster splats anchored to mesh boughs
     - Mid-Ground Wet Tussock Grass & Fern 3DGS equivalents: ~12k splats for direct Mesh vs 3DGS A/B toggle!
     Every splat stores decomposed PBR (`albedo, normal, roughness, sss`) + `windWeight` + `anchor` (NOT baked SH!)
     so 3DGS relights dynamically under overcast sky, dusk cottage glow, and intense sweeping headlights!
  3. 3D Signed Distance Field Volume (`sdf_grid.bin` — 96x64x96 `float32` SDF + RGB bounce albedo):
     - Exact smooth-min distance to dry-stone wall, wet boulders, slate verge, tree boughs, and volumetric
       foliage envelopes — powering real-time WebGPU `Fast-SDF-AO`, multi-bounce moss/chlorophyll GI, and
       a pure `SDF-Only` raymarch comparison mode!

Usage:
  python3 probes/foliage_hybrid/build_scottish_flora.py
"""
import json, math, struct
from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


def quat_from_axis_angle(axis, angle):
    a = axis / max(1e-6, float(np.linalg.norm(axis)))
    s = math.sin(0.5 * angle)
    return np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(0.5 * angle)], np.float32)


def quat_from_to(v0, v1):
    a = v0 / max(1e-6, float(np.linalg.norm(v0)))
    b = v1 / max(1e-6, float(np.linalg.norm(v1)))
    d = float(np.dot(a, b))
    if d > 0.9999:
        return np.array([0, 0, 0, 1], np.float32)
    if d < -0.9999:
        ortho = np.array([1, 0, 0], np.float32) if abs(a[0]) < 0.8 else np.array([0, 1, 0], np.float32)
        ax = np.cross(a, ortho)
        return quat_from_axis_angle(ax, math.pi)
    c = np.cross(a, b)
    q = np.array([c[0], c[1], c[2], 1.0 + d], np.float32)
    return q / max(1e-6, float(np.linalg.norm(q)))


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ], np.float32)


class MeshBuilder:
    """Packs vertices as 12 float32s (48 bytes):
      pos(3), windWeight(1), nrm(3), phase(1), col(3), matPack(1)
      where matPack encodes: kindId (int 0..7) + rough/sss packed cleanly!
    Actually let's use 16 float32s (64 bytes, 4x vec4f) for crystal-clear WGSL:
      v0: pos.xyz, windWeight
      v1: nrm.xyz, phase
      v2: albedo.rgb, roughness
      v3: sss, wetness, kindId, anchorY
    """
    def __init__(self):
        self.v = []
        self.idx = []

    def add_mesh(self, pos, nrm, col, rough, sss, wet, kind_id, wind_w, phase, anchor_y, tris):
        base = len(self.v)
        n = len(pos)
        for i in range(n):
            self.v.append([
                float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]), float(wind_w[i]),
                float(nrm[i, 0]), float(nrm[i, 1]), float(nrm[i, 2]), float(phase[i]),
                float(col[i, 0]), float(col[i, 1]), float(col[i, 2]), float(rough[i]),
                float(sss[i]), float(wet[i]), float(kind_id), float(anchor_y[i]),
            ])
        for t in tris:
            self.idx.extend([base + int(t[0]), base + int(t[1]), base + int(t[2])])

    def add_rock_box(self, cx, cy, cz, sx, sy, sz, col_rgb, rng, kind_id=0, sub=4, rot_y=0.0):
        # Subdivided rounded irregular Scottish fieldstone boulder
        u = np.linspace(-1, 1, sub + 1)
        pts, faces = [], []
        # Cube-sphere mapping for watertight smooth irregular granite/slate stone
        face_defs = [
            (0, 1, 2,  1), (0, 1, 2, -1),
            (0, 2, 1,  1), (0, 2, 1, -1),
            (1, 2, 0,  1), (1, 2, 0, -1),
        ]
        # Simple icosphere-like parametric grid (lat/lon) is cleaner & fast
        n_lat, n_lon = 7, 12
        verts = []
        for il in range(n_lat):
            th = math.pi * (il / (n_lat - 1))
            for io in range(n_lon):
                ph = 2.0 * math.pi * (io / n_lon)
                dx = math.sin(th) * math.cos(ph)
                dy = math.cos(th)
                dz = math.sin(th) * math.sin(ph)
                # Superellipsoid squaring for hand-dressed flat-bedded dry-stone slate!
                p_exp = 0.62
                ux = math.copysign(abs(dx) ** p_exp, dx)
                uy = math.copysign(abs(dy) ** p_exp, dy)
                uz = math.copysign(abs(dz) ** p_exp, dz)
                # Multi-freq rock bumpiness (deterministic hash on direction)
                h = 1.0 + 0.11 * math.sin(dx * 5.2 + cx * 3.1) * math.cos(dz * 4.7 + cy * 2.7) \
                        + 0.06 * math.sin(dy * 9.3 + cx * 7.1 + dz * 6.4)
                lx, ly, lz = ux * sx * 0.5 * h, uy * sy * 0.5 * h, uz * sz * 0.5 * h
                cr, sr = math.cos(rot_y), math.sin(rot_y)
                wx = cx + lx * cr - lz * sr
                wy = cy + ly
                wz = cz + lx * sr + lz * cr
                verts.append([wx, wy, wz])
        verts = np.array(verts, np.float32)
        tris = []
        for il in range(n_lat - 1):
            for io in range(n_lon):
                jn = (io + 1) % n_lon
                a = il * n_lon + io
                b = il * n_lon + jn
                c = (il + 1) * n_lon + jn
                d = (il + 1) * n_lon + io
                if il > 0:
                    tris.append([a, c, b])
                if il < n_lat - 2:
                    tris.append([a, d, c])
        tris = np.array(tris, np.int32)
        # Compute smooth vertex normals
        nrm = np.zeros_like(verts)
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        for c_i in range(3):
            np.add.at(nrm, tris[:, c_i], fn)
        nrm = normalize(nrm)
        # Mossy/wet top & damp dark stone base shading
        n = len(verts)
        top_moss = np.clip((nrm[:, 1] - 0.55) * 2.2, 0.0, 1.0) * (0.35 + 0.45 * rng.uniform())
        damp_base = np.clip(1.0 - verts[:, 1] / 0.55, 0.0, 1.0)
        base_c = np.array(col_rgb, np.float32)[None, :] * (0.72 + 0.28 * (1.0 - damp_base)[:, None])
        moss_c = np.array([0.055, 0.115, 0.038], np.float32)[None, :]
        col = base_c * (1.0 - top_moss[:, None] * 0.65) + moss_c * (top_moss[:, None] * 0.65)
        # Subtle stone mineral grain
        grain = 0.88 + 0.24 * np.sin(verts[:, 0] * 24.0 + verts[:, 2] * 19.0) * np.cos(verts[:, 1] * 28.0)
        col = np.clip(col * grain[:, None], 0.015, 0.55)
        rough = np.clip(0.32 + 0.30 * (1.0 - damp_base) + 0.25 * top_moss, 0.18, 0.85)
        wet = np.clip(0.72 + 0.25 * damp_base - 0.15 * top_moss, 0.35, 0.98)
        self.add_mesh(verts, nrm, col, rough, np.zeros(n), wet, kind_id, np.zeros(n), np.zeros(n), np.zeros(n), tris)

    def add_tube_branch(self, pts, radii, col_rgb, kind_id, wind_ws, phase_val, n_seg=7):
        """Extrude an organic tapered woody branch / stem tube along 3D polyline `pts`."""
        m = len(pts)
        verts, nrms, wws, cols, roughs, wets, ancs = [], [], [], [], [], [], []
        prev_u = np.array([1.0, 0.0, 0.0], np.float32)
        for i in range(m):
            if i == 0:
                t = pts[1] - pts[0]
            elif i == m - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            t = t / max(1e-6, float(np.linalg.norm(t)))
            u = prev_u - t * float(np.dot(prev_u, t))
            if float(np.linalg.norm(u)) < 1e-4:
                u = np.cross(t, np.array([0, 1, 0], np.float32) if abs(t[1]) < 0.8 else np.array([1, 0, 0], np.float32))
            u = u / max(1e-6, float(np.linalg.norm(u)))
            v = np.cross(t, u)
            prev_u = u
            r = radii[i]
            for j in range(n_seg):
                ang = 2.0 * math.pi * j / n_seg
                dir_r = math.cos(ang) * u + math.sin(ang) * v
                # Slight fissured bark ridge
                rf = r * (1.0 + 0.07 * math.sin(ang * 3.0 + i * 1.1))
                p = pts[i] + dir_r * rf
                verts.append(p)
                nrms.append(dir_r)
                wws.append(wind_ws[i])
                # Rain-darkened wet Scots pine / birch bark with subtle moss on upper side
                up_m = max(0.0, float(dir_r[1]) - 0.35) * 0.45
                c = np.array(col_rgb, np.float32) * (0.85 + 0.15 * (i / max(1, m - 1)))
                c = c * (1.0 - up_m) + np.array([0.055, 0.11, 0.035], np.float32) * up_m
                cols.append(c)
                roughs.append(0.38 + 0.25 * up_m)
                wets.append(0.82)
                ancs.append(pts[0, 1])
        tris = []
        for i in range(m - 1):
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                a, b = i * n_seg + j, i * n_seg + jn
                c, d = (i + 1) * n_seg + jn, (i + 1) * n_seg + j
                tris.append([a, b, c])
                tris.append([a, c, d])
        verts = np.array(verts, np.float32)
        nrms = normalize(np.array(nrms, np.float32))
        n = len(verts)
        self.add_mesh(verts, nrms, np.array(cols, np.float32), np.array(roughs, np.float32),
                      np.zeros(n, np.float32), np.array(wets, np.float32), kind_id,
                      np.array(wws, np.float32), np.full(n, phase_val, np.float32),
                      np.array(ancs, np.float32), np.array(tris, np.int32))

    def add_fern_frond(self, root_pos, yaw, pitch_deg, length, arch, rng, kind_id=2):
        """True botanical serrated Lady Fern / Bracken frond with curved rachis & 16 pairs of tapering pinnae!"""
        phase = float(rng.uniform(0, 6.28))
        # Central curved rachis stem (thin arched rib)
        n_rach = 14
        ca, sa = math.cos(yaw), math.sin(yaw)
        fwd = np.array([ca, 0.0, sa], np.float32)
        side = np.array([-sa, 0.0, ca], np.float32)
        up = np.array([0.0, 1.0, 0.0], np.float32)
        p0 = math.radians(pitch_deg)

        rach_pts, rach_r, rach_w = [], [], []
        for i in range(n_rach):
            u = i / (n_rach - 1)
            # Graceful parabolic cantilever arch that droops slightly under Atlantic rain weight
            s_len = u * length
            elev = math.sin(p0) * s_len - arch * (u ** 2.05) * length
            horiz = math.cos(p0) * s_len + 0.18 * (u ** 1.6) * length
            sway_lat = 0.03 * math.sin(u * 3.1 + phase) * length
            pt = root_pos + fwd * horiz + up * elev + side * sway_lat
            rach_pts.append(pt)
            rach_r.append(0.0055 * (1.0 - 0.72 * u))
            rach_w.append(0.04 + 0.96 * (u ** 1.65))
        rach_pts = np.array(rach_pts, np.float32)
        self.add_tube_branch(rach_pts, rach_r, [0.065, 0.115, 0.038], kind_id, rach_w, phase, n_seg=4)

        # Add 16 pairs of serrated lance-shaped wet pinnae along rachis (u = 0.14 .. 0.98)
        verts, nrms, cols, roughs, ssss, wets, wws, phs, ancs, tris = [], [], [], [], [], [], [], [], [], []
        n_pairs = 16
        for ip in range(n_pairs):
            u = 0.13 + 0.85 * (ip / (n_pairs - 1))
            idx_f = u * (n_rach - 1)
            i0 = min(n_rach - 2, int(idx_f))
            fr = idx_f - i0
            origin = rach_pts[i0] * (1.0 - fr) + rach_pts[i0 + 1] * fr
            tang = rach_pts[i0 + 1] - rach_pts[i0]
            tang = tang / max(1e-6, float(np.linalg.norm(tang)))
            lat = np.cross(up, tang)
            lat = lat / max(1e-6, float(np.linalg.norm(lat)))
            leaf_up = np.cross(tang, lat)

            # Botanical envelope: widest around u=0.38, tapering cleanly to tip!
            env = math.sin(math.pi * ((u - 0.08) / 0.96)) ** 0.78
            pin_len = length * 0.27 * max(0.12, env) * float(rng.uniform(0.90, 1.10))
            pin_w = pin_len * 0.21
            ww_base = 0.04 + 0.96 * (u ** 1.65)

            for sgn in (-1.0, 1.0):
                # Slight forward sweep + gentle upward V-dihedral + natural rain droop at pinna tip
                p_dir = (lat * sgn * 0.84 + tang * 0.44 + leaf_up * 0.16)
                p_dir = p_dir / max(1e-6, float(np.linalg.norm(p_dir)))
                p_side = np.cross(leaf_up, p_dir)
                p_side = p_side / max(1e-6, float(np.linalg.norm(p_side)))
                p_up = np.cross(p_dir, p_side)

                # 5-segment serrated pinna (creates real serrated wet fern shadow silhouettes!)
                b_idx = len(verts)
                n_s = 5
                for k in range(n_s):
                    t = k / (n_s - 1)
                    # Serrated sub-lobe ripple along blade width
                    serr = 1.0 + 0.28 * math.sin(t * math.pi * 6.0)
                    w_t = pin_w * math.sin(math.pi * (0.08 + 0.88 * t)) * serr * (1.0 - 0.35 * t)
                    droop = -0.14 * (t ** 2) * pin_len
                    center = origin + p_dir * (t * pin_len) + p_up * droop
                    # Rich Scottish wet bracken/lady-fern chlorophyll color (deep emerald base -> bright fresh tip)
                    c_leaf = np.array([
                        0.048 + 0.072 * u + 0.025 * t,
                        0.155 + 0.140 * u + 0.040 * t,
                        0.032 + 0.030 * u,
                    ], np.float32) * float(rng.uniform(0.92, 1.08))
                    # Left edge, midrib (slightly cupped!), right edge
                    v_l = center - p_side * w_t + p_up * (w_t * 0.14)
                    v_m = center
                    v_r = center + p_side * w_t + p_up * (w_t * 0.14)
                    nl = normalize(p_up + p_side * 0.25)
                    nm = p_up
                    nr = normalize(p_up - p_side * 0.25)
                    ww_k = ww_base + 0.16 * t
                    for vx, nx in ((v_l, nl), (v_m, nm), (v_r, nr)):
                        verts.append(vx); nrms.append(nx); cols.append(c_leaf)
                        roughs.append(0.24)   # rain-slick waxy wet fern cuticle!
                        ssss.append(0.88)     # strong translucent backlit green SSS!
                        wets.append(0.92)
                        wws.append(ww_k)
                        phs.append(phase + ip * 0.22 + sgn * 0.3)
                        ancs.append(root_pos[1])
                for k in range(n_s - 1):
                    r0 = b_idx + k * 3
                    r1 = b_idx + (k + 1) * 3
                    tris.append([r0, r0 + 1, r1 + 1]); tris.append([r0, r1 + 1, r1])
                    tris.append([r0 + 1, r0 + 2, r1 + 2]); tris.append([r0 + 1, r1 + 2, r1 + 1])

        self.add_mesh(np.array(verts, np.float32), normalize(np.array(nrms, np.float32)),
                      np.array(cols, np.float32), np.array(roughs, np.float32),
                      np.array(ssss, np.float32), np.array(wets, np.float32), kind_id,
                      np.array(wws, np.float32), np.array(phs, np.float32),
                      np.array(ancs, np.float32), np.array(tris, np.int32))
        return rach_pts

    def add_grass_tuft(self, center, n_blades, radius, h_range, rng, kind_id=3):
        """Gracefully arching curved wet Moorland Tussock Grass / Soft Rush PBR ribbons."""
        verts, nrms, cols, roughs, ssss, wets, wws, phs, ancs, tris = [], [], [], [], [], [], [], [], [], []
        n_seg = 5
        for _ in range(n_blades):
            ang = rng.uniform(0, 2 * math.pi)
            r = radius * math.sqrt(rng.uniform(0, 1))
            base = center + np.array([math.cos(ang) * r, 0.0, math.sin(ang) * r], np.float32)
            yaw = ang + rng.uniform(-0.7, 0.7)
            h = rng.uniform(h_range[0], h_range[1])
            bend = rng.uniform(0.35, 0.95) * h
            w0 = rng.uniform(0.0055, 0.0115)
            phase = rng.uniform(0, 6.28)
            fwd = np.array([math.cos(yaw), 0.0, math.sin(yaw)], np.float32)
            side = np.array([-math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
            # Mix lush wet green blades with Scottish golden-ochre moorland Molinia sedge tips!
            is_ochre = rng.uniform() < 0.28
            c_base = np.array([0.045, 0.11, 0.028], np.float32)
            c_tip = np.array([0.24, 0.21, 0.075], np.float32) if is_ochre else np.array([0.11, 0.23, 0.048], np.float32)
            b_idx = len(verts)
            for k in range(n_seg):
                t = k / (n_seg - 1)
                p = base + np.array([0, h * (t - 0.22 * t * t * t), 0], np.float32) + fwd * (bend * t * t)
                wt = w0 * (1.0 - 0.88 * t)
                c = c_base * (1.0 - t) + c_tip * t
                # Normal tilts slightly upward so rain catches overcast sky sheen!
                tang = normalize(np.array([fwd[0] * 2 * bend * t, h * (1 - 0.66 * t * t), fwd[2] * 2 * bend * t], np.float32))
                nrm = normalize(np.cross(side, tang))
                if nrm[1] < 0:
                    nrm = -nrm
                for sgn in (-1.0, 1.0):
                    verts.append(p + side * (sgn * wt))
                    nrms.append(nrm)
                    cols.append(c)
                    roughs.append(0.22)
                    ssss.append(0.72)
                    wets.append(0.90)
                    wws.append(t ** 1.75)
                    phs.append(phase)
                    ancs.append(base[1])
            for k in range(n_seg - 1):
                a = b_idx + k * 2
                tris.append([a, a + 1, a + 3])
                tris.append([a, a + 3, a + 2])
        self.add_mesh(np.array(verts, np.float32), normalize(np.array(nrms, np.float32)),
                      np.array(cols, np.float32), np.array(roughs, np.float32),
                      np.array(ssss, np.float32), np.array(wets, np.float32), kind_id,
                      np.array(wws, np.float32), np.array(phs, np.float32),
                      np.array(ancs, np.float32), np.array(tris, np.int32))


class SplatBuilder:
    """Packs relightable, wind-deformable 3D Gaussian Splats (24 float32s = 96 bytes, 6x vec4f):
      s0: pos.xyz, opacity
      s1: scale.xyz, windWeight
      s2: quat.xyzw
      s3: albedo.rgb, sss
      s4: normal.xyz, roughness
      s5: anchor.xyz, kindId   (0=heather, 1=sphagnum_moss, 2=pine_needles, 3=tussock_gs, 4=fern_gs)
    """
    def __init__(self):
        self.data = []

    def add(self, pos, scale, quat, opacity, albedo, normal, roughness, sss, wind_w, anchor, kind_id):
        nrm = normal / max(1e-6, float(np.linalg.norm(normal)))
        q = quat / max(1e-6, float(np.linalg.norm(quat)))
        self.data.append([
            pos[0], pos[1], pos[2], opacity,
            scale[0], scale[1], scale[2], wind_w,
            q[0], q[1], q[2], q[3],
            albedo[0], albedo[1], albedo[2], sss,
            nrm[0], nrm[1], nrm[2], roughness,
            anchor[0], anchor[1], anchor[2], float(kind_id),
        ])

    def add_heather_bush(self, center, rx, ry, rz, n_splats, rng, kind_id=0):
        """Scottish Purple Heather (`Calluna vulgaris`): sub-pixel flowering sprays + dark evergreen scale-leaves!"""
        n_sprays = max(24, n_splats // 28)
        per_spray = n_splats // n_sprays
        for _ in range(n_sprays):
            # Organic dome distribution radiating out from woody cushion core
            u = rng.uniform(0, 1) ** 0.5
            th = rng.uniform(0, 2 * math.pi)
            ph = rng.uniform(0.08, 1.38)
            dir_v = np.array([math.sin(ph) * math.cos(th), math.cos(ph), math.sin(ph) * math.sin(th)], np.float32)
            base = center + np.array([dir_v[0] * rx * 0.45 * u, max(0.0, dir_v[1] * ry * 0.35 * u), dir_v[2] * rz * 0.45 * u], np.float32)
            tip = center + np.array([dir_v[0] * rx * (0.72 + 0.36 * rng.uniform()),
                                     max(0.03, dir_v[1] * ry * (0.70 + 0.40 * rng.uniform())),
                                     dir_v[2] * rz * (0.72 + 0.36 * rng.uniform())], np.float32)
            spray_dir = normalize(tip - base)
            q_s = quat_from_to(np.array([0, 1, 0], np.float32), spray_dir)
            # Color variation per heather bush: deep Highland heather magenta-violet, soft dusty lilac, heather rose
            bloom_hue = rng.uniform()
            for j in range(per_spray):
                t = (j + rng.uniform(0, 1)) / per_spray
                p = base * (1.0 - t) + tip * t + rng.normal(0, 0.018, 3).astype(np.float32)
                # Lower 46% = dark woody twigs & deep evergreen scale-leaves; upper 54% = crisp Highland purple florets!
                is_blossom = t > 0.44 and (rng.uniform() < 0.72)
                if is_blossom:
                    if bloom_hue < 0.45:
                        col = np.array([0.28, 0.075, 0.27], np.float32) * rng.uniform(0.68, 1.25)
                    elif bloom_hue < 0.80:
                        col = np.array([0.38, 0.125, 0.34], np.float32) * rng.uniform(0.70, 1.22)
                    else:
                        col = np.array([0.44, 0.18, 0.36], np.float32) * rng.uniform(0.74, 1.18)
                    sc = np.array([rng.uniform(0.0045, 0.0085), rng.uniform(0.009, 0.017), rng.uniform(0.0045, 0.0085)], np.float32)
                    sss = 0.58
                    op = rng.uniform(0.80, 0.96)
                else:
                    col = np.array([0.032, 0.062, 0.026], np.float32) * rng.uniform(0.60, 1.25)
                    sc = np.array([rng.uniform(0.0055, 0.011), rng.uniform(0.013, 0.026), rng.uniform(0.0055, 0.011)], np.float32)
                    sss = 0.25
                    op = rng.uniform(0.84, 0.96)
                # Outward bush normal blended with sky-up normal -> soft spherical canopy lighting!
                nrm = normalize((p - center) * np.array([1.0, 1.4, 1.0], np.float32) + np.array([0, 0.28, 0], np.float32))
                self.add(p, sc, q_s, op, col, nrm, 0.78, sss, 0.12 + 0.88 * (t ** 1.5), center, kind_id)

    def add_sphagnum_moss(self, center, rx, ry, rz, n_splats, rng, kind_id=1):
        """Velvety wet emerald-olive Sphagnum moss cushion hugging Scottish dry-stone crevices!"""
        for _ in range(n_splats):
            # Pillow dome with crisp micro-tuft lobes
            th = rng.uniform(0, 2 * math.pi)
            u = rng.uniform(0, 1) ** 0.54
            r_h = math.sqrt(max(0.0, 1.0 - (0.88 * u) ** 2))
            lx = math.cos(th) * u * rx
            lz = math.sin(th) * u * rz
            lobe = 1.0 + 0.28 * math.sin(lx * 18.0 + center[0] * 5.0) * math.cos(lz * 18.0 + center[2] * 5.0) \
                       + 0.14 * math.sin(lx * 37.0 - lz * 31.0)
            ly = max(0.0, r_h * ry * lobe) + rng.uniform(-0.010, 0.012)
            p = center + np.array([lx, ly, lz], np.float32)
            # Crisp micro-fuzzy upright moss fibers -> fine tactile velvet splats!
            nrm = normalize(np.array([lx / max(0.05, rx), 1.35 * (ly / max(0.04, ry) + 0.35), lz / max(0.05, rz)], np.float32))
            q = quat_from_to(np.array([0, 1, 0], np.float32), normalize(nrm + rng.normal(0, 0.32, 3).astype(np.float32)))
            sc = np.array([rng.uniform(0.0055, 0.0105), rng.uniform(0.008, 0.016), rng.uniform(0.0055, 0.0105)], np.float32)
            # Deep damp Scottish Sphagnum: dark peat-emerald crevices -> rich olive-chartreuse fuzzy tips
            hi = np.clip(ly / max(0.04, ry), 0.0, 1.0) ** 1.45
            crev = 0.55 + 0.45 * np.clip(lobe - 0.55, 0.0, 1.0)
            col = np.array([0.022 + 0.068 * hi, 0.062 + 0.115 * hi, 0.012 + 0.018 * hi], np.float32) * crev * rng.uniform(0.72, 1.22)
            self.add(p, sc, q, rng.uniform(0.82, 0.96), col, nrm, 0.80, 0.42, 0.03 + 0.09 * hi, center, kind_id)

    def add_pine_needle_cluster(self, branch_pt, branch_dir, anchor_pt, wind_w, n_splats, rng, kind_id=2):
        """Scots Pine (`Pinus sylvestris`) anisotropic blue-green wet needle tufts anchored to mesh boughs!"""
        for _ in range(n_splats):
            # Radiating needle rosette around twig
            th = rng.uniform(0, 2 * math.pi)
            elev = rng.uniform(-0.45, 0.85)
            d = normalize(np.array([math.cos(th) * math.cos(elev), math.sin(elev), math.sin(th) * math.cos(elev)], np.float32))
            rad_off = rng.uniform(0.01, 0.14)
            p = branch_pt + d * rad_off + rng.normal(0, 0.025, 3).astype(np.float32)
            # Fine long anisotropic needle splats (length 5-7x thickness -> razor-real pine tuft silhouette!)
            q = quat_from_to(np.array([0, 1, 0], np.float32), d)
            sc = np.array([rng.uniform(0.005, 0.009), rng.uniform(0.032, 0.058), rng.uniform(0.005, 0.009)], np.float32)
            # Deep Scottish Scots Pine blue-green needles (darker interior, brighter wet rain-slick tips)
            out_f = np.clip(rad_off / 0.14, 0.0, 1.0)
            col = np.array([0.028 + 0.024 * out_f, 0.085 + 0.075 * out_f, 0.044 + 0.032 * out_f], np.float32) * rng.uniform(0.78, 1.22)
            nrm = normalize(d * 0.65 + np.array([0, 0.65, 0], np.float32))
            self.add(p, sc, q, rng.uniform(0.74, 0.94), col, nrm, 0.34, 0.42, wind_w, anchor_pt, kind_id)

    def add_tussock_grass_splats(self, center, n_blades, radius, h_range, rng, kind_id=3):
        """Anisotropic blade-ellipsoid 3DGS tussock grass (for direct Mesh vs 3DGS grass comparison & mid-ground)."""
        for _ in range(n_blades):
            ang = rng.uniform(0, 2 * math.pi)
            r = radius * math.sqrt(rng.uniform(0, 1))
            base = center + np.array([math.cos(ang) * r, 0.0, math.sin(ang) * r], np.float32)
            yaw = ang + rng.uniform(-0.6, 0.6)
            h = rng.uniform(h_range[0], h_range[1])
            bend = rng.uniform(0.30, 0.85) * h
            fwd = np.array([math.cos(yaw), 0.0, math.sin(yaw)], np.float32)
            is_ochre = rng.uniform() < 0.32
            c_base = np.array([0.028, 0.072, 0.018], np.float32)
            c_tip = np.array([0.16, 0.135, 0.045], np.float32) if is_ochre else np.array([0.068, 0.155, 0.032], np.float32)
            for k in range(5):
                t = (k + 0.5) / 5.0
                p = base + np.array([0, h * (t - 0.22 * t ** 3), 0], np.float32) + fwd * (bend * t * t)
                tang = normalize(np.array([fwd[0] * 2 * bend * t, h * (1 - 0.66 * t * t), fwd[2] * 2 * bend * t], np.float32))
                q = quat_from_to(np.array([0, 1, 0], np.float32), tang)
                sc = np.array([0.0045 * (1.0 - 0.55 * t), h * 0.13, 0.003 * (1.0 - 0.55 * t)], np.float32)
                c = c_base * (1.0 - t) + c_tip * t
                nrm = normalize(np.array([-tang[1] * fwd[0], max(0.3, 1.0 - abs(tang[1]) * 0.3), -tang[1] * fwd[2]], np.float32))
                self.add(p, sc, q, 0.88, c, nrm, 0.52, 0.55, t ** 1.75, base, kind_id)

    def add_fern_splats(self, rach_pts_list, rng, kind_id=4):
        """3DGS-only representation of the Lady Fern (for pure 3DGS vs Mesh vs Triple-Hybrid comparison!)."""
        for rach_pts in rach_pts_list:
            m = len(rach_pts)
            root = rach_pts[0]
            for i in range(1, m):
                u = i / (m - 1)
                p_c = rach_pts[i]
                tang = normalize(rach_pts[i] - rach_pts[i - 1])
                lat = normalize(np.cross(np.array([0, 1, 0], np.float32), tang))
                env = math.sin(math.pi * max(0.05, min(0.95, u))) ** 0.78
                span = 0.24 * env
                for sgn in (-1.0, 1.0):
                    for k in range(4):
                        f = (k + 0.5) / 4.0
                        p = p_c + lat * (sgn * f * span) + tang * (0.04 * f) + rng.normal(0, 0.008, 3).astype(np.float32)
                        d = normalize(lat * sgn * 0.85 + tang * 0.45)
                        q = quat_from_to(np.array([0, 1, 0], np.float32), d)
                        sc = np.array([0.012, 0.032 * (1.0 - 0.3 * f), 0.005], np.float32)
                        c = np.array([0.05 + 0.07 * u, 0.16 + 0.14 * u, 0.032 + 0.03 * u], np.float32)
                        self.add(p, sc, q, 0.84, c, np.array([0, 1, 0], np.float32), 0.26, 0.86, 0.05 + 0.95 * (u ** 1.65), root, kind_id)


def build_sdf_volume(sdf_prims, bmin, bmax, nx=96, ny=64, nz=96):
    """Build 3D Signed Distance Field + Material Bounce Albedo grid (`rgba16float`-ready float32 RGBA:
    R = signed distance (m), GBA = nearest surface bounce RGB albedo for multi-bounce moss/chlorophyll GI!)."""
    xs = np.linspace(bmin[0], bmax[0], nx, dtype=np.float32)
    ys = np.linspace(bmin[1], bmax[1], ny, dtype=np.float32)
    zs = np.linspace(bmin[2], bmax[2], nz, dtype=np.float32)
    # Grid layout: (nz, ny, nx) so WebGPU 3D texture (width=nx, height=ny, depth=nz) matches C-order!
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")

    # Ground plane with subtle roadside drainage slope
    ground_y = -0.02 + 0.03 * np.sin(X * 0.85) - 0.04 * np.clip(Z - 0.6, 0.0, 2.0)
    dist = Y - ground_y
    col_r = np.full_like(dist, 0.08)
    col_g = np.full_like(dist, 0.095)
    col_b = np.full_like(dist, 0.08)

    def smin(a, b, k):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
        return b * (1.0 - h) + a * h - k * h * (1.0 - h), h

    for pr in sdf_prims:
        kind = pr["type"]
        c = pr["col"]
        if kind == "ellipsoid":
            cx, cy, cz = pr["center"]
            rx, ry, rz = pr["radii"]
            k0 = np.sqrt(((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 + ((Z - cz) / rz) ** 2)
            k1 = np.sqrt(((X - cx) / (rx * rx)) ** 2 + ((Y - cy) / (ry * ry)) ** 2 + ((Z - cz) / (rz * rz)) ** 2)
            d = k0 * (k0 - 1.0) / np.maximum(k1, 1e-5)
        elif kind == "box":
            cx, cy, cz = pr["center"]
            hx, hy, hz = pr["half"]
            r_rad = pr.get("round", 0.04)
            qx = np.abs(X - cx) - hx
            qy = np.abs(Y - cy) - hy
            qz = np.abs(Z - cz) - hz
            d = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2) + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0) - r_rad
        elif kind == "capsule":
            ax, ay, az = pr["a"]
            bx, by, bz = pr["b"]
            rad = pr["r"]
            bax, bay, baz = bx - ax, by - ay, bz - az
            ba2 = max(1e-6, bax*bax + bay*bay + baz*baz)
            h = np.clip(((X - ax)*bax + (Y - ay)*bay + (Z - az)*baz) / ba2, 0.0, 1.0)
            d = np.sqrt((X - ax - bax*h)**2 + (Y - ay - bay*h)**2 + (Z - az - baz*h)**2) - rad
        else:
            continue
        sm_k = pr.get("smin", 0.06)
        dist, h_blend = smin(dist, d, sm_k)
        # Update nearest bounce color smoothly (h_blend near 0 means new primitive dominates!)
        w_new = 1.0 - h_blend
        col_r = col_r * (1.0 - w_new) + c[0] * w_new
        col_g = col_g * (1.0 - w_new) + c[1] * w_new
        col_b = col_b * (1.0 - w_new) + c[2] * w_new

    grid = np.stack([dist, col_r, col_g, col_b], axis=-1).astype(np.float32)
    return grid


def main():
    rng = np.random.default_rng(20261129)
    mb = MeshBuilder()
    sb = SplatBuilder()
    sdf_prims = []

    # ------------------------------------------------------------------
    # 1. WET SLATE ROADSIDE VERGE & PUDDLE FLOOR (kind_id = 0)
    # ------------------------------------------------------------------
    gx, gz = 44, 36
    xs = np.linspace(-3.4, 3.4, gx, dtype=np.float32)
    zs = np.linspace(-2.4, 2.8, gz, dtype=np.float32)
    Xg, Zg = np.meshgrid(xs, zs)
    Yg = -0.02 + 0.03 * np.sin(Xg * 0.85) - 0.04 * np.clip(Zg - 0.6, 0.0, 2.0) \
         + 0.015 * np.sin(Xg * 4.5 + Zg * 3.8)
    g_pos = np.stack([Xg, Yg, Zg], axis=-1).reshape(-1, 3)
    g_tris = []
    for j in range(gz - 1):
        for i in range(gx - 1):
            a = j * gx + i
            g_tris.append([a, a + gx, a + gx + 1])
            g_tris.append([a, a + gx + 1, a + 1])
    g_tris = np.array(g_tris, np.int32)
    g_nrm = np.zeros_like(g_pos)
    v0, v1, v2 = g_pos[g_tris[:, 0]], g_pos[g_tris[:, 1]], g_pos[g_tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for ci in range(3):
        np.add.at(g_nrm, g_tris[:, ci], fn)
    g_nrm = normalize(g_nrm)
    # Wet slate & mossy earthy verge shading (puddle strip in front z > 0.75!)
    puddle = np.clip((g_pos[:, 2] - 0.68) * 1.8, 0.0, 1.0) * (0.5 + 0.5 * np.sin(g_pos[:, 0] * 1.6 + 0.5))
    moss_v = np.clip(1.0 - (g_pos[:, 2] + 0.2) * 0.85, 0.0, 1.0)
    g_col = np.zeros_like(g_pos)
    g_col[:, 0] = 0.055 * (1 - moss_v) + 0.042 * moss_v
    g_col[:, 1] = 0.060 * (1 - moss_v) + 0.088 * moss_v
    g_col[:, 2] = 0.062 * (1 - moss_v) + 0.034 * moss_v
    g_col *= (1.0 - 0.40 * puddle[:, None])
    g_rough = np.clip(0.55 * (1.0 - puddle) + 0.05 * puddle, 0.04, 0.85)
    g_wet = np.clip(0.62 + 0.38 * puddle, 0.5, 1.0)
    n_g = len(g_pos)
    mb.add_mesh(g_pos, g_nrm, g_col, g_rough, np.zeros(n_g), g_wet, 0, np.zeros(n_g), np.zeros(n_g), np.zeros(n_g), g_tris)

    # ------------------------------------------------------------------
    # 2. WET SCOTTISH DRY-STONE DYKE (WALL) & BOULDERS (kind_id = 0)
    #    Positioned at z = -0.85..-0.40 -> acts BOTH as authentic Highland wall
    #    AND as the real shadow-receiving plaster/stone wall for intense-light plant shadows!
    # ------------------------------------------------------------------
    # Recessed dark peat-slate core slab behind the hand-laid fieldstones (zero sky light-leaks through dry-stone joints!)
    bw_pos = np.array([
        [-2.35, -0.02, -0.86], [ 2.30, -0.02, -0.86], [ 2.30, 1.24, -0.86], [-2.35, 1.24, -0.86],
        [-2.35, -0.02, -0.70], [ 2.30, -0.02, -0.70], [ 2.30, 1.24, -0.70], [-2.35, 1.24, -0.70],
    ], np.float32)
    bw_tris = np.array([[4,5,6],[4,6,7],[0,2,1],[0,3,2],[3,7,6],[3,6,2]], np.int32)
    bw_nrm = np.array([[0,0,-1],[0,0,-1],[0,0,-1],[0,0,-1],[0,0,1],[0,0,1],[0,0,1],[0,0,1]], np.float32)
    bw_col = np.tile(np.array([0.024, 0.027, 0.025], np.float32), (8, 1))
    mb.add_mesh(bw_pos, bw_nrm, bw_col, np.full(8, 0.88), np.zeros(8), np.full(8, 0.5), 0, np.zeros(8), np.zeros(8), np.zeros(8), bw_tris)

    stone_pal = [
        (0.095, 0.102, 0.108),
        (0.082, 0.088, 0.082),
        (0.118, 0.110, 0.096),
        (0.072, 0.078, 0.088),
        (0.105, 0.102, 0.086),
    ]
    courses = [
        (0.14, 0.28, 0.42),
        (0.38, 0.24, 0.38),
        (0.60, 0.22, 0.36),
        (0.81, 0.21, 0.34),
        (1.01, 0.20, 0.32),
        (1.20, 0.19, 0.30),
    ]
    for c_idx, (cy, sh, sd_z) in enumerate(courses):
        x = -2.35 + (0.14 if c_idx % 2 == 1 else 0.0)
        while x < 2.25:
            sw = float(rng.uniform(0.32, 0.54))
            cx = x + sw * 0.5
            cz = -0.74 + float(rng.uniform(-0.04, 0.05))
            col = stone_pal[int(rng.integers(0, len(stone_pal)))]
            mb.add_rock_box(cx, cy, cz, sw * 0.99, sh * 0.99, sd_z, col, rng, kind_id=0, rot_y=float(rng.uniform(-0.07, 0.07)))
            x += sw + 0.008
    # Wall SDF core (smooth union of stone wall block + foreground mossy boulders)
    sdf_prims.append({"type": "box", "center": [0.0, 0.66, -0.78], "half": [2.35, 0.66, 0.21], "round": 0.06, "smin": 0.08, "col": [0.10, 0.11, 0.10]})

    # Foreground mossy Scottish granite boulders flanking the ditch & wall foot
    boulders = [
        (-1.25, 0.18, -0.25, 0.62, 0.42, 0.48),
        (-0.55, 0.12, -0.30, 0.48, 0.30, 0.38),
        ( 0.82, 0.20, -0.22, 0.68, 0.44, 0.52),
        ( 1.52, 0.14, -0.10, 0.52, 0.34, 0.44),
        (-1.68, 0.14,  0.18, 0.54, 0.32, 0.42),
    ]
    for bx, by, bz, sx, sy, sz in boulders:
        mb.add_rock_box(bx, by, bz, sx, sy, sz, (0.095, 0.105, 0.10), rng, kind_id=0, rot_y=float(rng.uniform(-0.4, 0.4)))
        sdf_prims.append({"type": "ellipsoid", "center": [bx, by, bz], "radii": [sx * 0.48, sy * 0.48, sz * 0.48], "smin": 0.07, "col": [0.07, 0.11, 0.05]})

    # ------------------------------------------------------------------
    # 3. SCOTS PINE / BIRCH WOODY BOUGH (Triangle Mesh PBR, kind_id = 1)
    #    + 20,000 ANISOTROPIC NEEDLE CLUSTER 3D GAUSSIAN SPLATS (kind_id = 2)
    # ------------------------------------------------------------------
    trunk_pts = np.array([
        [ 1.65, -0.05, -1.15],
        [ 1.58,  0.55, -1.05],
        [ 1.44,  1.22, -0.90],
        [ 1.25,  1.88, -0.72],
        [ 1.05,  2.55, -0.58],
    ], np.float32)
    mb.add_tube_branch(trunk_pts, [0.16, 0.13, 0.105, 0.085, 0.065], [0.13, 0.085, 0.062], 1, [0.0, 0.02, 0.05, 0.09, 0.14], 0.4, n_seg=9)
    for i in range(len(trunk_pts) - 1):
        sdf_prims.append({"type": "capsule", "a": trunk_pts[i].tolist(), "b": trunk_pts[i+1].tolist(), "r": 0.11, "smin": 0.06, "col": [0.11, 0.08, 0.06]})

    boughs = [
        # Main sweeping Scots pine bough overhanging the stone wall & ferns
        np.array([[1.36, 1.55, -0.82], [0.88, 1.68, -0.55], [0.28, 1.76, -0.32], [-0.32, 1.70, -0.18], [-0.82, 1.58, -0.10]], np.float32),
        np.array([[1.22, 1.98, -0.70], [0.70, 2.15, -0.45], [0.08, 2.20, -0.26], [-0.48, 2.10, -0.12]], np.float32),
        np.array([[1.48, 1.18, -0.92], [1.05, 1.28, -0.52], [0.58, 1.32, -0.24]], np.float32),
        # Sub-twigs
        np.array([[0.55, 1.72, -0.42], [0.35, 1.85, -0.05], [0.12, 1.82,  0.22]], np.float32),
        np.array([[-0.05, 1.74, -0.24], [-0.28, 1.90, 0.05], [-0.52, 1.86, 0.24]], np.float32),
    ]
    for bi, bpts in enumerate(boughs):
        m = len(bpts)
        rads = np.linspace(0.055 if bi < 3 else 0.028, 0.012, m)
        wws = np.linspace(0.08, 0.65, m)
        mb.add_tube_branch(bpts, rads, [0.11, 0.075, 0.055], 1, wws, 1.2 + bi * 0.7, n_seg=6)
        for j in range(1, m):
            sdf_prims.append({"type": "capsule", "a": bpts[j-1].tolist(), "b": bpts[j].tolist(), "r": 0.16, "smin": 0.12, "col": [0.035, 0.10, 0.05]})
            # Populate dense anisotropic Scots pine needle 3DGS clusters along outer twigs!
            n_cl = 1200 if bi < 3 else 950
            bdir = normalize(bpts[j] - bpts[j-1])
            for sub_k in range(3):
                t = (sub_k + 0.5) / 3.0
                pt = bpts[j-1] * (1 - t) + bpts[j] * t
                sb.add_pine_needle_cluster(pt, bdir, bpts[0], float(wws[j]), n_cl // 3, rng, kind_id=2)

    # ------------------------------------------------------------------
    # 4. WET LADY FERN / BRACKEN CLUMPS (Archetype #1 — Crisp Serrated Mesh Fronds + 3DGS alt)
    #    Placed right in front of the wet dry-stone wall so intense light casts crisp frond shadows!
    # ------------------------------------------------------------------
    fern_clumps = [
        (np.array([-0.14, 0.04, -0.22], np.float32), 12, (0.68, 1.04)),
        (np.array([ 0.58, 0.24, -0.28], np.float32),  9, (0.56, 0.86)),
        (np.array([-0.92, 0.28, -0.30], np.float32),  8, (0.52, 0.80)),
    ]
    all_rach_pts = []
    for c_pos, n_fronds, len_rng in fern_clumps:
        for fi in range(n_fronds):
            # Fan outward toward viewer & along wall
            yaw = math.radians(-145.0 + 290.0 * (fi / max(1, n_fronds - 1)) + float(rng.uniform(-12, 12)))
            pitch = float(rng.uniform(30.0, 62.0))
            fl = float(rng.uniform(len_rng[0], len_rng[1]))
            arch = float(rng.uniform(0.32, 0.52))
            rp = mb.add_fern_frond(c_pos + rng.normal(0, 0.03, 3).astype(np.float32), yaw, pitch, fl, arch, rng, kind_id=2)
            all_rach_pts.append(rp)
        # Volumetric SDF bounce/AO envelope for fern clump
        sdf_prims.append({"type": "ellipsoid", "center": (c_pos + np.array([0, 0.32, 0.10])).tolist(), "radii": [0.42, 0.28, 0.38], "smin": 0.10, "col": [0.06, 0.20, 0.04]})
    # Also emit 3DGS fern comparison splats (toggled ONLY in `gs_only` mode so Hybrid uses crisp Mesh ferns!)
    sb.add_fern_splats(all_rach_pts, rng, kind_id=4)

    # ------------------------------------------------------------------
    # 5. SCOTTISH PURPLE HEATHER (`Calluna vulgaris`, 24k 3DGS Splats, kind_id = 0)
    #    Crowning the wet dry-stone wall & flank banks (sub-pixel fuzzy blossoms!)
    # ------------------------------------------------------------------
    heather_bushes = [
        (np.array([-1.55, 1.24, -0.72], np.float32), 0.55, 0.42, 0.42, 5500),
        (np.array([-0.68, 1.26, -0.74], np.float32), 0.50, 0.38, 0.40, 5000),
        (np.array([ 0.24, 1.24, -0.72], np.float32), 0.46, 0.36, 0.38, 4500),
        (np.array([-1.32, 0.16,  0.22], np.float32), 0.52, 0.36, 0.42, 5000),
        (np.array([ 1.28, 0.22,  0.08], np.float32), 0.48, 0.34, 0.40, 4500),
    ]
    for h_c, rx, ry, rz, ns in heather_bushes:
        sb.add_heather_bush(h_c, rx, ry, rz, ns, rng, kind_id=0)
        sdf_prims.append({"type": "ellipsoid", "center": (h_c + np.array([0, ry * 0.42, 0])).tolist(), "radii": [rx * 0.78, ry * 0.62, rz * 0.78], "smin": 0.10, "col": [0.22, 0.10, 0.20]})

    # ------------------------------------------------------------------
    # 6. VELVETY EMERALD SPHAGNUM MOSS CUSHIONS (16k 3DGS Splats, kind_id = 1)
    #    Hugging wet stone tops & boulder crevices!
    # ------------------------------------------------------------------
    moss_pads = [
        (np.array([-1.24, 0.36, -0.22], np.float32), 0.34, 0.14, 0.28, 3000),
        (np.array([-0.55, 0.25, -0.28], np.float32), 0.28, 0.12, 0.24, 2400),
        (np.array([ 0.84, 0.39, -0.18], np.float32), 0.36, 0.15, 0.30, 3200),
        (np.array([-0.15, 1.27, -0.68], np.float32), 0.42, 0.12, 0.24, 2600),
        (np.array([ 0.92, 1.26, -0.68], np.float32), 0.44, 0.13, 0.26, 2600),
        (np.array([ 0.18, 0.06, -0.45], np.float32), 0.32, 0.11, 0.22, 2200),
    ]
    for m_c, rx, ry, rz, ns in moss_pads:
        sb.add_sphagnum_moss(m_c, rx, ry, rz, ns, rng, kind_id=1)
        sdf_prims.append({"type": "ellipsoid", "center": m_c.tolist(), "radii": [rx * 0.82, ry * 0.75, rz * 0.82], "smin": 0.08, "col": [0.05, 0.18, 0.035]})

    # ------------------------------------------------------------------
    # 7. WET MOORLAND TUSSOCK GRASS & RUSHES (Archetype #4 — Foreground Mesh Ribbons + Mid-Ground 3DGS!)
    # ------------------------------------------------------------------
    fg_tufts = [
        (np.array([-0.82, -0.01,  0.34], np.float32), 95, 0.22, (0.28, 0.54)),
        (np.array([ 0.36, -0.01,  0.30], np.float32), 105, 0.24, (0.26, 0.56)),
        (np.array([ 1.18,  0.00,  0.42], np.float32), 90, 0.22, (0.24, 0.48)),
        (np.array([-1.65,  0.00,  0.52], np.float32), 85, 0.22, (0.24, 0.50)),
    ]
    for tc, nb, rad, hr in fg_tufts:
        mb.add_grass_tuft(tc, nb, rad, hr, rng, kind_id=3)
    # Mid-ground / ditch bank anisotropic 3DGS tussock splats (~6,000 splats)
    mg_tufts = [
        (np.array([-0.42, 0.02, -0.02], np.float32), 260, 0.32, (0.25, 0.48)),
        (np.array([ 0.92, 0.02,  0.14], np.float32), 240, 0.30, (0.24, 0.46)),
        (np.array([-1.85, 0.02, -0.18], np.float32), 220, 0.34, (0.26, 0.50)),
        (np.array([ 1.72, 0.02, -0.26], np.float32), 220, 0.34, (0.26, 0.50)),
    ]
    for tc, nb, rad, hr in mg_tufts:
        sb.add_tussock_grass_splats(tc, nb, rad, hr, rng, kind_id=3)

    # ------------------------------------------------------------------
    # 8. EXPORT BINARY ASSETS (meshes.bin, splats.bin, sdf_grid.bin, meta.json)
    # ------------------------------------------------------------------
    v_arr = np.array(mb.v, dtype=np.float32)
    i_arr = np.array(mb.idx, dtype=np.uint32)
    s_arr = np.array(sb.data, dtype=np.float32)

    bmin = [-2.6, -0.25, -1.6]
    bmax = [ 2.6,  2.75,  1.6]
    nx, ny, nz = 96, 64, 96
    sdf_grid = build_sdf_volume(sdf_prims, bmin, bmax, nx, ny, nz)

    with open(OUT_DIR / "meshes.bin", "wb") as f:
        f.write(struct.pack("<II", len(v_arr), len(i_arr)))
        f.write(v_arr.tobytes())
        f.write(i_arr.tobytes())

    with open(OUT_DIR / "splats.bin", "wb") as f:
        f.write(struct.pack("<I", len(s_arr)))
        f.write(s_arr.tobytes())

    with open(OUT_DIR / "sdf_grid.bin", "wb") as f:
        f.write(struct.pack("<III6f", nx, ny, nz, *bmin, *bmax))
        f.write(sdf_grid.tobytes())

    meta = {
        "verts": int(len(v_arr)),
        "tris": int(len(i_arr) // 3),
        "splats": int(len(s_arr)),
        "sdf_dims": [nx, ny, nz],
        "sdf_bmin": bmin,
        "sdf_bmax": bmax,
        "mesh_mb": round((OUT_DIR / "meshes.bin").stat().st_size / 1e6, 2),
        "splats_mb": round((OUT_DIR / "splats.bin").stat().st_size / 1e6, 2),
        "sdf_mb": round((OUT_DIR / "sdf_grid.bin").stat().st_size / 1e6, 2),
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("SCOTTISH_FLORA_BUILT", json.dumps(meta))


if __name__ == "__main__":
    main()
