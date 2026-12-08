#!/usr/bin/env python3
"""Blender 5.2 AnyMachine Hard-Surface Articulated 2046 Highland Micro-Jeep Builder (Pass 3 — Car A: 3a6467c2).

Built religiously to:
  - Approved Midjourney Front (`Screenshot 11.06.28 PM`) & Side (`Screenshot 11.06.22 PM`) close-ups + 6-view sheet
  - Fable's exact pixel-measured proportions:
      WB = 1.86m (xf=+0.93, xr=-0.93), Length = 2.76m, Width = 1.56m over flares (body 1.44m),
      Height = 1.70m, Beltline = 1.145m, B-pillar = 195mm, Side glass ~540x420mm w/ R=75mm rounded gaskets,
      Tires = chunky 255/70R15 (OD 693mm, width 255mm, 20mm silhouette-breaking shoulder lugs),
      Tail-lamps = AMBER OVER RED, Roof = slate-blue 3-ribbed skin w/ dark drip-rail & front visor,
      Coils = dark weathered industrial charcoal steel, Full legible underbody in Bottom view!
  - Astra's AnyMachine hard-surface geometry techniques:
      ring_plate pure-quad rounded-corner window apertures & swept D-gaskets, faceted hexagonal recessed
      headlamp nacelles w/ rolled bezel + deep spun chrome parabolic reflector + glass lens + outboard amber,
      integrated folded slate-blue wheel-arch flares (zero black sticks!), crisp 4mm recessed door/tailgate
      shut-line reveals, lathe-revolved deep-dish olive-drab stamped steelies, and exact evaluated split-normal export!

All 34 parts (0..33) are built in EXACT CHASSIS-LOCAL NEUTRAL RIDE-HEIGHT BIND SPACE matched 1:1 to `jeep_kinematics.json`!
"""
import json
import math
import struct
from pathlib import Path
import numpy as np

import bpy
import bmesh
from mathutils import Vector, Matrix

ROOT = Path(__file__).resolve().parents[1]
HERO_DIR = ROOT / "scenes/03-forest-house/terrain/hero_assets"
BLEND_DIR = ROOT / "scenes/03-forest-house/assets/blender"
BLEND_DIR.mkdir(parents=True, exist_ok=True)
KIN_PATH = HERO_DIR / "jeep_kinematics.json"

# Material IDs packed as vcol.r = MAT_ID / 16.0
MAT_PAINT      = 0   # Weathered slate-blue folded-sheet body paint (Marso I2M PBR!)
MAT_DARK_STEEL = 1   # Boxed ladder frame, gaskets, hinges, arms, dark lamp throats, drip rail (Marso I2M PBR!)
MAT_ALUMINUM   = 2   # Cast-aluminum portal gearboxes, diagonal grab bar, skid, diff fins, scuff pad
MAT_OLIVE_RIM  = 3   # Olive-drab 15x7J deep-dish stamped steel wheels (Marso I2M PBR!)
MAT_RUBBER     = 4   # 255/70R15 mud-terrain tires, mudflaps, CV boots, rack gaiters
MAT_COIL       = 5   # Weathered dark charcoal-iron coil-over springs (matches Midjourney ref!)
MAT_CHROME     = 6   # Spun parabolic headlamp reflectors, damper piston rods, rotors, lug nuts, B-pillar buttons
MAT_HEADLAMP   = 7   # Clear convex headlamp lens / warm filament core
MAT_AMBER      = 8   # Upper-outboard amber indicators, side repeaters, rear upper amber lamps
MAT_TAILLIGHT  = 9   # Lower rear red brake/tail lamps (AMBER OVER RED!)
MAT_HV_ORANGE  = 10  # Regulatory safety-orange e-drive HV conduit loop
MAT_INTERIOR   = 11  # Dark matte RHD cabin seats, dash, wheel, floor, cargo crate
MAT_GLASS      = 12  # Rain-wet green-tinted cabin glass (exported to scene03_jeep_glass.hmesh)
MAT_ROPE       = 13  # Grey synthetic winch rope / subtle brushed muffler steel

# Part IDs (stored as exact float in vcol.a)
P_CHASSIS = 0
P_FL_LCA, P_FL_UCA, P_FL_UPRIGHT, P_FL_WHEEL, P_FL_TIEROD, P_FL_CV, P_FL_SHK_BAR, P_FL_SHK_PIS, P_FL_COIL = range(1, 10)
P_FR_LCA, P_FR_UCA, P_FR_UPRIGHT, P_FR_WHEEL, P_FR_TIEROD, P_FR_CV, P_FR_SHK_BAR, P_FR_SHK_PIS, P_FR_COIL = range(10, 19)
P_REAR_AXLE, P_RL_WHEEL, P_RR_WHEEL = 19, 20, 21
P_RL_LINK, P_RR_LINK, P_R_UPPER, P_R_PANHARD, P_R_DSHAFT = 22, 23, 24, 25, 26
P_RL_SHK_BAR, P_RL_SHK_PIS, P_RL_COIL = 27, 28, 29
P_RR_SHK_BAR, P_RR_SHK_PIS, P_RR_COIL = 30, 31, 32
P_WIPER = 33
P_STEER_WHEEL = 34


def mud_chassis(p: Vector) -> float:
    low = max(0.0, 1.0 - max(p.z - 0.34, 0.0) / 0.50) ** 1.30
    rear_boost = 0.24 if p.x < -1.05 else (0.18 if abs(p.x - 0.93) < 0.44 or abs(p.x + 0.93) < 0.44 else 0.0)
    flank = min(1.0, abs(p.y) / 0.62)
    return float(np.clip(low * (0.55 + 0.45 * flank) + rear_boost * max(0.0, 1.0 - max(p.z - 0.42, 0.0) / 0.65), 0.0, 1.0))


def rounded_poly_2d(pts, radii, segs=6):
    """Generates a clean CCW 2D polygon with exact tangent circular fillets at every corner!"""
    n = len(pts)
    out = []
    for i in range(n):
        p_prev = Vector(pts[(i - 1) % n])
        p_cur = Vector(pts[i])
        p_next = Vector(pts[(i + 1) % n])
        r = radii[i] if isinstance(radii, (list, tuple)) else float(radii)
        if r <= 1e-5:
            out.append((p_cur.x, p_cur.y))
            continue
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1, l2 = v1.length, v2.length
        u1, u2 = v1 / max(l1, 1e-6), v2 / max(l2, 1e-6)
        dot = float(np.clip(u1.dot(u2), -0.999, 0.999))
        ang = math.acos(dot)
        tan_half = math.tan(0.5 * ang)
        dist = min(r / max(tan_half, 1e-4), 0.42 * min(l1, l2))
        r_eff = dist * tan_half
        t1 = p_cur + u1 * dist
        t2 = p_cur + u2 * dist
        bis = (u1 + u2)
        if bis.length < 1e-6:
            out.append((p_cur.x, p_cur.y))
            continue
        bis.normalize()
        c = p_cur + bis * (r_eff / max(math.sin(0.5 * ang), 1e-4))
        a1 = math.atan2(t1.y - c.y, t1.x - c.x)
        a2 = math.atan2(t2.y - c.y, t2.x - c.x)
        da = a2 - a1
        while da > math.pi:
            da -= 2 * math.pi
        while da < -math.pi:
            da += 2 * math.pi
        for s in range(segs + 1):
            a = a1 + da * (s / segs)
            out.append((c.x + r_eff * math.cos(a), c.y + r_eff * math.sin(a)))
    return out


class MeshAcc:
    """Clean AnyMachine-style isolated BMesh accumulator with pure-quad ring_plate, lathe, sweep & weighted normals!"""
    def __init__(self):
        self.verts = []
        self.tris = []

    def _commit_bm(self, bm, mat_id: int, part_id: int, ao_val=0.88, mud_fn=None, smooth=False, uv_proj="box"):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bmesh.ops.triangulate(bm, faces=bm.faces[:], quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.normal_update()
        if smooth:
            v_map = {}
            for v in bm.verts:
                p = v.co
                n = v.normal.normalized() if v.normal.length > 1e-6 else Vector((0, 0, 1))
                u, w = self._uv(p, n, uv_proj)
                m_v = mud_fn(p) if callable(mud_fn) else float(mud_fn or 0.0)
                ao_v = ao_val(p) if callable(ao_val) else float(ao_val)
                v_map[v.index] = len(self.verts)
                self.verts.append([p.x, p.y, p.z, n.x, n.y, n.z, u, w,
                                   mat_id / 16.0, float(np.clip(ao_v, 0.15, 1.0)), float(np.clip(m_v, 0.0, 1.0)), float(part_id)])
            for f in bm.faces:
                if len(f.verts) == 3:
                    self.tris.append([v_map[f.verts[0].index], v_map[f.verts[1].index], v_map[f.verts[2].index]])
        else:
            for f in bm.faces:
                if len(f.verts) != 3:
                    continue
                fn = f.normal.normalized() if f.normal.length > 1e-6 else Vector((0, 0, 1))
                tri = []
                for v in f.verts:
                    p = v.co
                    u, w = self._uv(p, fn, uv_proj)
                    m_v = mud_fn(p) if callable(mud_fn) else float(mud_fn or 0.0)
                    ao_v = ao_val(p) if callable(ao_val) else float(ao_val)
                    tri.append(len(self.verts))
                    self.verts.append([p.x, p.y, p.z, fn.x, fn.y, fn.z, u, w,
                                       mat_id / 16.0, float(np.clip(ao_v, 0.15, 1.0)), float(np.clip(m_v, 0.0, 1.0)), float(part_id)])
                self.tris.append(tri)
        bm.free()

    @staticmethod
    def _uv(p: Vector, n: Vector, mode: str):
        if mode == "windshield":
            return (float(np.clip((p.y + 0.60) / 1.20, 0.0, 1.0)),
                    float(np.clip((p.z - 1.16) / 0.48, 0.0, 1.0)))
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        if az >= ax and az >= ay:
            return (p.x * 0.75, p.y * 0.75)
        if ay >= ax:
            return (p.x * 0.75, p.z * 0.75)
        return (p.y * 0.75, p.z * 0.75)

    def add_box(self, center, size, mat_id, part_id, rot_mat=None, bevel=0.0, seg=1, ao=0.88, mud=0.0, smooth=False):
        bm = bmesh.new()
        M = Matrix.Translation(Vector(center))
        if rot_mat is not None:
            M = M @ rot_mat.to_4x4()
        M = M @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=M)
        if bevel > 0.0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=seg, affect="EDGES", clamp_overlap=True)
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_cyl(self, p0, p1, r0, r1, segs, mat_id, part_id, cap=True, ao=0.86, mud=0.25, smooth=True):
        p0, p1 = Vector(p0), Vector(p1)
        ax = p1 - p0
        L = ax.length
        if L < 1e-5:
            return
        q = Vector((0, 0, 1)).rotation_difference(ax / L)
        M = Matrix.Translation(0.5 * (p0 + p1)) @ q.to_matrix().to_4x4()
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=segs, radius1=r0, radius2=r1, depth=L, matrix=M)
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_prism_y(self, xz_pts, y0, y1, mat_id, part_id, bevel=0.0, ao=0.88, mud=mud_chassis, smooth=False):
        bm = bmesh.new()
        n = len(xz_pts)
        va = [bm.verts.new((x, y0, z)) for (x, z) in xz_pts]
        vb = [bm.verts.new((x, y1, z)) for (x, z) in xz_pts]
        bm.faces.new(va)
        bm.faces.new(list(reversed(vb)))
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((va[i], va[j], vb[j], vb[i]))
        if bevel > 0.0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_loft(self, rings, mat_id, part_id, cap_start=True, cap_end=True, ao=0.88, mud=mud_chassis, smooth=False):
        """Lofts a sequence of N-point 3D cross-section rings into a solid watertight surface!"""
        bm = bmesh.new()
        vrings = [[bm.verts.new(tuple(p)) for p in ring] for ring in rings]
        n = len(vrings[0])
        for r0, r1 in zip(vrings, vrings[1:]):
            for i in range(n):
                j = (i + 1) % n
                bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
        if cap_start:
            bm.faces.new(list(reversed(vrings[0])))
        if cap_end:
            bm.faces.new(vrings[-1])
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_ring_plate(self, O, ex, ey, outer_2d, inner_2d, t0, t1, mat_id, part_id, bev=0.0, ao=0.88, mud=0.05, smooth=False):
        """AnyMachine hs.py pure-quad plate with a rounded/faceted aperture (equal vertex counts outer & inner)!"""
        O, ex, ey = Vector(O), Vector(ex).normalized(), Vector(ey).normalized()
        ez = ex.cross(ey).normalized()
        N = len(outer_2d)
        assert len(inner_2d) == N
        P = lambda q, t: O + ex * q[0] + ey * q[1] + ez * t
        bm = bmesh.new()
        vo0 = [bm.verts.new(P(q, t0)) for q in outer_2d]
        vo1 = [bm.verts.new(P(q, t1)) for q in outer_2d]
        vi0 = [bm.verts.new(P(q, t0)) for q in inner_2d]
        vi1 = [bm.verts.new(P(q, t1)) for q in inner_2d]
        for i in range(N):
            j = (i + 1) % N
            bm.faces.new((vo1[i], vo1[j], vi1[j], vi1[i]))
            bm.faces.new((vo0[j], vo0[i], vi0[i], vi0[j]))
            bm.faces.new((vo0[i], vo0[j], vo1[j], vo1[i]))
            bm.faces.new((vi0[j], vi0[i], vi1[i], vi1[j]))
        if bev > 0.0:
            bm.normal_update()
            ed = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > 0.9]
            if ed:
                bmesh.ops.bevel(bm, geom=ed, offset=bev, segments=1, affect="EDGES", clamp_overlap=True)
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_tube_loop_2d(self, O, ex, ey, loop_2d, r_w, r_d, mat_id, part_id, z_off=0.0, ao=0.72, mud=0.02):
        """Sweeps a closed D-section black rubber gasket around a 2D aperture loop in plane (O, ex, ey)!"""
        O, ex, ey = Vector(O), Vector(ex).normalized(), Vector(ey).normalized()
        ez = ex.cross(ey).normalized()
        N = len(loop_2d)
        # Compute 2D centroid to orient outward radial direction consistently
        cx = sum(p[0] for p in loop_2d) / N
        cy = sum(p[1] for p in loop_2d) / N
        # 8-point rounded D-section in (in-plane radial, out-of-plane normal)
        sec = [(r_w * math.cos(a), r_d * math.sin(a)) for a in [k * 2 * math.pi / 8 for k in range(8)]]
        bm = bmesh.new()
        rings = []
        for i in range(N):
            p_prev = Vector(loop_2d[(i - 1) % N])
            p_cur = Vector(loop_2d[i])
            p_next = Vector(loop_2d[(i + 1) % N])
            t = (p_next - p_prev).normalized()
            rad = Vector((t.y, -t.x))
            if rad.dot(p_cur - Vector((cx, cy))) < 0:
                rad = -rad
            p3 = O + ex * p_cur.x + ey * p_cur.y + ez * z_off
            r3 = ex * rad.x + ey * rad.y
            rings.append([bm.verts.new(p3 + r3 * sw + ez * sd) for (sw, sd) in sec])
        for i in range(N):
            inxt = (i + 1) % N
            for k in range(8):
                kn = (k + 1) % 8
                bm.faces.new((rings[i][k], rings[inxt][k], rings[inxt][kn], rings[i][kn]))
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=True)

    def add_pane_loop_2d(self, O, ex, ey, loop_2d, z_off, thickness, mat_id, part_id, uv_proj="box", ao=0.92, mud=0.0):
        """Builds a solid rounded-corner glass/panel sheet inside a 2D loop in plane (O, ex, ey)!"""
        O, ex, ey = Vector(O), Vector(ex).normalized(), Vector(ey).normalized()
        ez = ex.cross(ey).normalized()
        N = len(loop_2d)
        bm = bmesh.new()
        va = [bm.verts.new(O + ex * p[0] + ey * p[1] + ez * (z_off + 0.5 * thickness)) for p in loop_2d]
        vb = [bm.verts.new(O + ex * p[0] + ey * p[1] + ez * (z_off - 0.5 * thickness)) for p in loop_2d]
        bm.faces.new(va)
        bm.faces.new(list(reversed(vb)))
        for i in range(N):
            j = (i + 1) % N
            bm.faces.new((va[i], va[j], vb[j], vb[i]))
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=False, uv_proj=uv_proj)

    def add_lathe_axis(self, origin, axis, profile, segs, mat_id, part_id, ao=0.85, mud=0.30, smooth=True):
        """Revolves [(r, axial_offset), ...] around arbitrary axis through origin (great for wheels & reflectors!)."""
        O = Vector(origin)
        ez = Vector(axis).normalized()
        ref = Vector((1, 0, 0)) if abs(ez.x) < 0.8 else Vector((0, 0, 1))
        ex = (ref - ez * ref.dot(ez)).normalized()
        ey = ez.cross(ex).normalized()
        bm = bmesh.new()
        rings = []
        for r, ax_z in profile:
            if r <= 1e-6:
                rings.append([bm.verts.new(O + ez * ax_z)])
            else:
                rings.append([bm.verts.new(O + ez * ax_z + (ex * math.cos(i / segs * 2 * math.pi) +
                              ey * math.sin(i / segs * 2 * math.pi)) * r) for i in range(segs)])
        for a, b in zip(rings, rings[1:]):
            for i in range(segs):
                j = (i + 1) % segs
                if len(a) == 1 and len(b) == 1:
                    continue
                if len(a) == 1:
                    bm.faces.new((a[0], b[j], b[i]))
                elif len(b) == 1:
                    bm.faces.new((a[i], a[j], b[0]))
                else:
                    bm.faces.new((a[i], a[j], b[j], b[i]))
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_sweep_path_y(self, xz_path, sec_profile, side_sign, mat_id, part_id, ao=0.86, mud=mud_chassis, smooth=False):
        """Sweeps a closed 2D cross-section [(n_out_xz, y_abs), ...] along an (x, z) arch rail on side `side_sign`!"""
        M = len(xz_path)
        K = len(sec_profile)
        bm = bmesh.new()
        rings = []
        for i in range(M):
            p = Vector((xz_path[i][0], 0.0, xz_path[i][1]))
            if i == 0:
                t = Vector((xz_path[1][0] - xz_path[0][0], 0.0, xz_path[1][1] - xz_path[0][1])).normalized()
            elif i == M - 1:
                t = Vector((xz_path[-1][0] - xz_path[-2][0], 0.0, xz_path[-1][1] - xz_path[-2][1])).normalized()
            else:
                t1 = Vector((xz_path[i][0] - xz_path[i - 1][0], 0.0, xz_path[i][1] - xz_path[i - 1][1])).normalized()
                t2 = Vector((xz_path[i + 1][0] - xz_path[i][0], 0.0, xz_path[i + 1][1] - xz_path[i][1])).normalized()
                t = (t1 + t2).normalized()
            # Outward normal in XZ plane pointing AWAY from wheel center (upward at crown!)
            n_xz = Vector((-t.z, 0.0, t.x))
            if n_xz.z < 0 and i == M // 2:
                n_xz = -n_xz
            ring = []
            for dn, dy_abs in sec_profile:
                q = p + n_xz * dn
                ring.append(bm.verts.new((q.x, side_sign * dy_abs, q.z)))
            rings.append(ring)
        for i in range(M - 1):
            for k in range(K):
                kn = (k + 1) % K
                bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=smooth)

    def add_helical_coil(self, p0, p1, R_coil, r_wire, n_turns, mat_id, part_id, ao=0.80, mud=0.45):
        p0, p1 = Vector(p0), Vector(p1)
        ax = p1 - p0
        L = ax.length
        if L < 1e-4:
            return
        z_d = ax / L
        ref = Vector((1, 0, 0)) if abs(z_d.x) < 0.8 else Vector((0, 1, 0))
        u_d = (ref - z_d * ref.dot(z_d)).normalized()
        v_d = z_d.cross(u_d).normalized()
        pad = min(0.032, L * 0.14)
        p_st = p0 + z_d * pad
        L_eff = max(L - 2.0 * pad, 0.02)
        n_seg, n_ring = 64, 8
        centers = [p_st + z_d * ((i / n_seg) * L_eff) + (u_d * math.cos(i / n_seg * n_turns * 2 * math.pi) +
                   v_d * math.sin(i / n_seg * n_turns * 2 * math.pi)) * R_coil for i in range(n_seg + 1)]
        bm = bmesh.new()
        rings = []
        for i in range(n_seg + 1):
            t_v = (centers[min(n_seg, i + 1)] - centers[max(0, i - 1)]).normalized()
            rad = (centers[i] - (p_st + z_d * ((i / n_seg) * L_eff))).normalized()
            bn = t_v.cross(rad).normalized()
            rings.append([bm.verts.new(centers[i] + (rad * math.cos(j / n_ring * 2 * math.pi) +
                          bn * math.sin(j / n_ring * 2 * math.pi)) * r_wire) for j in range(n_ring)])
        for i in range(n_seg):
            for j in range(n_ring):
                jn = (j + 1) % n_ring
                bm.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
        self._commit_bm(bm, mat_id, part_id, ao_val=ao, mud_fn=mud, smooth=True)


# =============================================================================
# 1. Sculpted Stubby Cab-Forward Body Shell — Religious Match to Car A 3a6467c2!
# =============================================================================
def build_body_shell(acc: MeshAcc, glass: MeshAcc):
    """Pass 4 Religious Match to Midjourney Front (`11.06.28 PM`) & Side (`11.06.22 PM`) + Fable measurements:
      - Wheelbase = 1.86 m (front axle x = +0.93, rear axle x = -0.93)
      - Body Length = 2.74 m (x: -1.35 .. +1.39; ZERO boxy front bumper!)
      - Squat Planted Height = 1.64 m (lowered ~50mm vs Pass 3! Beltline = 1.10 m, Roof = 1.625 m)
      - Wide 860mm Front Door (x: -0.36..+0.50) w/ DIAGONAL REAR-LOWER CUT parallel to grab bar!
      - Exact 195mm Painted B-Pillar (x: -0.46..-0.265), 620x390mm Door Glass, 540x390mm Rear Glass!
      - Forward-raked rear tail (roof ends x = -1.16 vs beltline x = -1.34)!
      - Full-height side-hinged rear door (window inside door!) + Amber/Red/Clear 3-zone tail lamps!
      - +20% bolder M-gullwing hexagonal headlamp pods + open roller-fairlead winch (NO boxy beam!)
    """
    Z_BELT = 1.100
    Z_ROOF = 1.615

    # --- A. LOWER BODY FLANKS WITH INTEGRATED FOLDED SLATE-BLUE ARCHES & REFERENCE-ACCURATE DOOR ---
    # End flank_poly cleanly at the A-pillar panel seam (x = 0.515) so fend_top (x = 0.518..1.356)
    # owns the entire front fender volume above the wheel arch with ZERO side or top coplanar overlap!
    flank_poly = [
        (-1.34, 0.52), (-1.28, 0.52),
        (-1.22, 0.80), (-0.64, 0.80), (-0.48, 0.37),
        (0.46, 0.37),
        (0.515, 0.60),
        (0.515, Z_BELT),
        (-1.33, Z_BELT),
        (-1.35, 1.04),
    ]
    for sy in (-1.0, +1.0):
        y_in = sy * 0.56
        y_out = sy * 0.715
        y0, y1 = (y_in, y_out) if sy > 0 else (y_out, y_in)
        acc.add_prism_y(flank_poly, y0, y1, MAT_PAINT, P_CHASSIS, bevel=0.010, ao=0.88, mud=mud_chassis)

        # SOLID WATERTIGHT INNER WHEELHOUSE TUBS (front & rear arches completely sealed — zero daylight leaks, tucked under hood!)
        acc.add_prism_y([(0.44, 0.38), (0.58, 0.79), (1.30, 0.79), (1.34, 0.75), (1.34, 0.84), (0.44, 0.96)],
                        sy * 0.32 if sy > 0 else sy * 0.60, sy * 0.60 if sy > 0 else sy * 0.32,
                        MAT_DARK_STEEL, P_CHASSIS, ao=0.38, mud=0.92)
        acc.add_prism_y([(-1.33, 0.50), (-1.22, 0.81), (-0.63, 0.81), (-0.45, 0.38), (-0.45, 1.02), (-1.33, 1.02)],
                        sy * 0.32 if sy > 0 else sy * 0.60, sy * 0.60 if sy > 0 else sy * 0.32,
                        MAT_DARK_STEEL, P_CHASSIS, ao=0.38, mud=0.95)
        # Inner wheelhouse vertical backing walls (tucked cleanly below hood & beltline — zero poke-through!)
        acc.add_box((0.84, sy * 0.325, 0.64), (0.76, 0.030, 0.34), MAT_DARK_STEEL, P_CHASSIS, ao=0.34, mud=0.88)
        acc.add_box((-0.88, sy * 0.335, 0.68), (0.82, 0.030, 0.40), MAT_DARK_STEEL, P_CHASSIS, ao=0.34, mud=0.90)

        # INTEGRATED FOLDED SLATE-BLUE FRONT TRAPEZOIDAL WHEEL-ARCH FLARE (wraps around front tire matching ref!)
        front_arch_rail = rounded_poly_2d(
            [(0.47, 0.42), (0.58, 0.785), (1.28, 0.785), (1.36, 0.735)],
            [0.0, 0.045, 0.040, 0.0], segs=4
        )
        flare_sec = [(0.0, 0.68), (0.048, 0.68), (0.052, 0.762), (0.036, 0.778), (0.008, 0.778), (-0.008, 0.748), (-0.008, 0.68)]
        acc.add_sweep_path_y(front_arch_rail, flare_sec, sy, MAT_PAINT, P_CHASSIS, ao=0.89, mud=mud_chassis)
        # Crisp painted upper fender shoulder ledge running cleanly from headlamp pod to A-pillar
        front_shelf = [(0.54, 0.80), (1.350, 0.79), (1.350, 0.86), (0.55, 0.88)]
        fy0, fy1 = (sy * 0.684, sy * 0.755) if sy > 0 else (sy * 0.755, sy * 0.684)
        acc.add_prism_y(front_shelf, fy0, fy1, MAT_PAINT, P_CHASSIS, bevel=0.008, ao=0.90, mud=mud_chassis)
        acc.add_box((1.22, sy * 0.772, 0.832), (0.056, 0.018, 0.026), MAT_AMBER, P_CHASSIS, bevel=0.004, ao=0.94, mud=0.18)
        acc.add_box((0.55, sy * 0.732, 1.055), (0.052, 0.022, 0.026), MAT_AMBER, P_CHASSIS, bevel=0.004, ao=0.94, mud=0.08)

        # INTEGRATED FOLDED SLATE-BLUE REAR TRAPEZOIDAL WHEEL-ARCH FLARE
        rear_arch_rail = rounded_poly_2d([(-1.30, 0.52), (-1.22, 0.825), (-0.64, 0.825), (-0.47, 0.44)], [0.0, 0.045, 0.045, 0.0], segs=4)
        acc.add_sweep_path_y(rear_arch_rail, flare_sec, sy, MAT_PAINT, P_CHASSIS, ao=0.88, mud=mud_chassis)
        # Heavy dark protective steel rocker sill step beam between front & rear wheel arches (exact match to ref!)
        acc.add_box((0.0, sy * 0.705, 0.395), (0.94, 0.078, 0.058), MAT_DARK_STEEL, P_CHASSIS, bevel=0.005, ao=0.58, mud=0.88)
        # Pale-grey stone-guard scuff pad on upper-rear shoulder corner
        acc.add_box((-1.08, sy * 0.750, 0.860), (0.28, 0.046, 0.028), MAT_ALUMINUM, P_CHASSIS, bevel=0.006, ao=0.84, mud=0.45)
        # Diagonal brushed-aluminum grab/step bar right on angled front slope of rear arch flare!
        acc.add_cyl((-0.44, sy * 0.775, 0.49), (-0.58, sy * 0.775, 0.75), 0.013, 0.013, 10, MAT_ALUMINUM, P_CHASSIS, ao=0.88, mud=0.42)
        acc.add_box((-0.44, sy * 0.752, 0.49), (0.032, 0.036, 0.032), MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.55)
        acc.add_box((-0.58, sy * 0.752, 0.75), (0.032, 0.036, 0.032), MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.38)
        for vi in range(3):
            acc.add_box((-1.30, sy * 0.725, 0.64 + vi * 0.038), (0.092, 0.015, 0.013), MAT_DARK_STEEL, P_CHASSIS, ao=0.52, mud=0.72)

        # REFERENCE-ACCURATE SCULPTED FRONT DOOR (x: -0.36..+0.49) — diagonal rear cut, stepped lower sill,
        # horizontal shoulder crease, twin external front hinges & recessed pocket handle!
        jamb_poly = [(0.502, Z_BELT - 0.005), (-0.365, Z_BELT - 0.005), (-0.365, 0.76), (-0.16, 0.43), (0.455, 0.43), (0.502, 0.74)]
        jy0, jy1 = (sy * 0.710, sy * 0.721) if sy > 0 else (sy * 0.721, sy * 0.710)
        acc.add_prism_y(jamb_poly, jy0, jy1, MAT_DARK_STEEL, P_CHASSIS, ao=0.36, mud=0.45)
        # Outer painted door skin inset cleanly inside jamb -> razor-sharp authentic shut-line reveal!
        door_poly = rounded_poly_2d(
            [(0.494, Z_BELT - 0.012), (-0.357, Z_BELT - 0.012), (-0.357, 0.765), (-0.155, 0.438), (0.448, 0.438), (0.494, 0.745)],
            [0.010, 0.010, 0.024, 0.038, 0.028, 0.014], segs=4
        )
        dy0, dy1 = (sy * 0.717, sy * 0.735) if sy > 0 else (sy * 0.735, sy * 0.717)
        acc.add_prism_y(door_poly, dy0, dy1, MAT_PAINT, P_CHASSIS, bevel=0.006, ao=0.90, mud=mud_chassis)
        # Upper-door stamped shoulder band (matches reference horizontal beltline crease!)
        upper_band = rounded_poly_2d([(0.475, 1.045), (-0.340, 1.045), (-0.340, 0.855), (0.475, 0.855)], [0.012]*4, segs=3)
        uy0, uy1 = (sy * 0.731, sy * 0.743) if sy > 0 else (sy * 0.743, sy * 0.731)
        acc.add_prism_y(upper_band, uy0, uy1, MAT_PAINT, P_CHASSIS, bevel=0.005, ao=0.91, mud=mud_chassis)
        # Lower-door recessed pocket relief panel (exact trapezoidal contour matching reference!)
        swage_poly = rounded_poly_2d(
            [(0.39, 0.79), (-0.27, 0.79), (-0.12, 0.50), (0.39, 0.50)],
            [0.032, 0.032, 0.038, 0.038], segs=4
        )
        sy0, sy1 = (sy * 0.730, sy * 0.742) if sy > 0 else (sy * 0.742, sy * 0.730)
        acc.add_prism_y(swage_poly, sy0, sy1, MAT_PAINT, P_CHASSIS, bevel=0.005, ao=0.87, mud=mud_chassis)
        # Recessed dark door handle pocket + flush grab bar at rear upper corner of door (exact ref match!)
        acc.add_box((-0.24, sy * 0.742, 0.960), (0.126, 0.018, 0.056), MAT_DARK_STEEL, P_CHASSIS, bevel=0.005, ao=0.52, mud=0.06)
        acc.add_box((-0.24, sy * 0.748, 0.965), (0.098, 0.016, 0.022), MAT_DARK_STEEL, P_CHASSIS, bevel=0.004, ao=0.76, mud=0.04)
        # Twin exposed front door barrel hinges on forward jamb (visible in ref Left & Right!)
        for hz in (0.64, 0.96):
            acc.add_box((0.492, sy * 0.736, hz), (0.042, 0.024, 0.034), MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.68, mud=0.22)

        # 4 SLANTED COWL GILL SLOTS RAKED PARALLEL TO A-PILLAR!
        gill_rot = Matrix.Rotation(math.radians(-22.0), 3, "Y")
        for gi in range(4):
            gx = 0.64 + gi * 0.042
            acc.add_box((gx, sy * 0.722, 0.995), (0.016, 0.016, 0.110), MAT_DARK_STEEL, P_CHASSIS,
                        rot_mat=gill_rot, ao=0.38, mud=0.10)

        # Twin exposed chrome dome latches/hinge buttons on exact 195mm painted B-pillar (x = -0.38)!
        for bz in (1.23, 1.46):
            by_t = 0.715 - (bz - Z_BELT) / (Z_ROOF - Z_BELT) * 0.135
            acc.add_cyl((-0.37, sy * (by_t - 0.008), bz), (-0.37, sy * (by_t + 0.022), bz),
                        0.021, 0.016, 14, MAT_CHROME, P_CHASSIS, ao=0.92, mud=0.04)

    # Recessed square fuel/charge filler pocket + round cap on RIGHT rear quarter (-Y, behind rear window!)
    acc.add_box((-1.15, -0.708, 1.14), (0.130, 0.026, 0.130), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.55, mud=0.15)
    acc.add_cyl((-1.15, -0.718, 1.14), (-1.15, -0.730, 1.14), 0.040, 0.036, 14, MAT_DARK_STEEL, P_CHASSIS, ao=0.78, mud=0.12)

    # --- A2. SOLID ENGINE BAY CORE, FIREWALL, FULL BELLY PAN & CARGO FLOOR (ZERO HOLLOW CHASSIS/BODY!) ---
    # Front cabin firewall closing engine bay from cabin (x=0.45, full body width)
    acc.add_box((0.46, 0.0, 0.78), (0.065, 1.24, 0.64), MAT_DARK_STEEL, P_CHASSIS, ao=0.36, mud=0.72)
    # Dense under-hood engine/inverter/radiator core tucked cleanly BEHIND winch (winch & fog lamps stay 100% open & legible!)
    acc.add_box((0.78, 0.0, 0.66), (0.56, 0.60, 0.32), MAT_DARK_STEEL, P_CHASSIS, bevel=0.010, ao=0.34, mud=0.78)
    acc.add_box((1.06, 0.0, 0.64), (0.05, 0.58, 0.28), MAT_DARK_STEEL, P_CHASSIS, ao=0.32, mud=0.75)
    # Full continuous underbody floorpan + rear cargo floor sealing entire chassis from below!
    acc.add_box((-0.08, 0.0, 0.505), (2.42, 1.18, 0.048), MAT_DARK_STEEL, P_CHASSIS, ao=0.44, mud=0.88)
    # Rear cargo floor bulkhead behind rear wheelhouse (closes rear arch completely)
    acc.add_box((-0.88, 0.0, 0.72), (0.86, 0.66, 0.36), MAT_DARK_STEEL, P_CHASSIS, ao=0.36, mud=0.85)
    # Rear interior cargo deck + low seatback bulkhead so front/rear glass views look solid & furnished
    acc.add_box((-0.86, 0.0, 0.88), (0.82, 1.18, 0.055), MAT_INTERIOR, P_CHASSIS, ao=0.45, mud=0.0)
    acc.add_box((-0.44, 0.0, 0.78), (0.06, 1.18, 0.52), MAT_INTERIOR, P_CHASSIS, ao=0.44, mud=0.0)

    # --- B. ICONIC "M-GULLWING" FOLDED NOSE (chunkier reference silhouette!), HEX HEADLAMP PODS & HOOD LOUVRES! ---
    hood_core = [(0.48, 0.77), (1.35, 0.76), (1.39, 0.825), (1.36, 0.945), (0.50, Z_BELT), (0.45, Z_BELT - 0.02)]
    acc.add_prism_y(hood_core, -0.405, +0.405, MAT_PAINT, P_CHASSIS, bevel=0.010, ao=0.90, mud=mud_chassis)
    for sy in (-1.0, +1.0):
        # Dark recessed hood shut-line channel (starts 1 mm outside hood_core's 0.405 -> zero coplanar fight!)
        acc.add_prism_y([(0.52, 0.79), (1.348, 0.79), (1.348, 0.935), (0.52, Z_BELT - 0.01)],
                        sy * 0.406 if sy > 0 else sy * 0.426, sy * 0.426 if sy > 0 else sy * 0.406,
                        MAT_DARK_STEEL, P_CHASSIS, ao=0.34, mud=0.20)
        # Single continuous front fender prism (x: 0.518..1.356, |Y|: 0.424..0.715) — ZERO overlap with flank_poly!
        fend_top = [(0.518, 0.775), (1.28, 0.775), (1.356, 0.735), (1.356, 0.955), (0.518, Z_BELT)]
        fy0, fy1 = (sy * 0.424, sy * 0.715) if sy > 0 else (sy * 0.715, sy * 0.424)
        acc.add_prism_y(fend_top, fy0, fy1, MAT_PAINT, P_CHASSIS, bevel=0.011, ao=0.90, mud=mud_chassis)

    hood_tilt = Matrix.Rotation(math.radians(11.5), 3, "Y")
    for li in range(5):
        t = li / 4.0
        lx = 0.66 + t * 0.44
        lz = 1.076 - t * 0.090
        lw = 0.54 - t * 0.04
        acc.add_box((lx, 0.0, lz - 0.002), (0.036, lw, 0.012), MAT_DARK_STEEL, P_CHASSIS, rot_mat=hood_tilt, ao=0.34, mud=0.06)
        acc.add_box((lx - 0.016, 0.0, lz + 0.007), (0.024, lw + 0.012, 0.010), MAT_PAINT, P_CHASSIS, rot_mat=hood_tilt, bevel=0.002, ao=0.92, mud=0.04)

    # Solid smooth painted lower center nose panel (M-gullwing center bridge!)
    acc.add_box((1.365, 0.0, 0.82), (0.075, 0.80, 0.145), MAT_PAINT, P_CHASSIS, bevel=0.010, ao=0.88, mud=0.40)
    acc.add_cyl((1.395, 0.0, 0.82), (1.408, 0.0, 0.82), 0.020, 0.018, 12, MAT_DARK_STEEL, P_CHASSIS, ao=0.48, mud=0.25)

    # +20% BOLDER FACETED HEXAGONAL HEADLAMP NACELLES (deep optical reflector bowl + dark rim + amber corner!)
    for sy in (-1.0, +1.0):
        def hex_pts(scale_y, scale_z):
            raw = [
                (-0.165 * sy, +0.132),
                (+0.130 * sy, +0.132),
                (+0.210 * sy, +0.038),
                (+0.130 * sy, -0.112),
                (-0.085 * sy, -0.112),
                (-0.165 * sy, -0.028),
            ]
            if sy < 0:
                raw = list(reversed(raw))
            return [(p[0] * scale_y, p[1] * scale_z) for p in raw]

        pod_O = Vector((1.34, sy * 0.565, 0.790))
        outer_h = hex_pts(1.00, 1.00)
        inner_h = hex_pts(0.78, 0.76)
        acc.add_ring_plate(pod_O, (0, 1, 0), (0, 0, 1), outer_h, inner_h, -0.08, +0.072,
                           MAT_PAINT, P_CHASSIS, bev=0.009, ao=0.88, mud=0.35)
        acc.add_pane_loop_2d(pod_O, (0, 1, 0), (0, 0, 1), inner_h, +0.002, 0.022,
                             MAT_DARK_STEEL, P_CHASSIS, ao=0.26, mud=0.45)

        # Properly centered 172mm round recessed sealed-beam headlamp inside the hex opening
        # (inner hex Z spans 0.705..0.890 -> center 0.797; rim radius 0.085 clears bottom & top frame cleanly!)
        hl_c = Vector((1.368, sy * 0.535, 0.797))
        acc.add_lathe_axis(hl_c, (1, 0, 0),
                           [(0.076, -0.020), (0.085, -0.020), (0.085, +0.032), (0.077, +0.032), (0.075, +0.008)],
                           28, MAT_DARK_STEEL, P_CHASSIS, ao=0.45, mud=0.22)
        # Smooth satin-silver parabolic reflector bowl (MAT_ROPE = satin aluminum/silver reflector -> soft even silver luminance, ZERO bullseye!)
        bowl_prof = [
            (0.001, -0.032), (0.022, -0.030), (0.043, -0.022), (0.062, -0.008), (0.075, +0.012),
        ]
        acc.add_lathe_axis(hl_c, (1, 0, 0), bowl_prof, 28, MAT_ROPE, P_CHASSIS, ao=0.96, mud=0.0)
        # Subtle central halogen bulb + compact silver/dark cap
        acc.add_cyl(hl_c + Vector((-0.028, 0, 0)), hl_c + Vector((-0.006, 0, 0)), 0.011, 0.010, 14, MAT_CHROME, P_CHASSIS, ao=0.98, mud=0.0)
        acc.add_cyl(hl_c + Vector((-0.006, 0, 0)), hl_c + Vector((+0.004, 0, 0)), 0.012, 0.008, 14, MAT_ALUMINUM, P_CHASSIS, ao=0.80, mud=0.0)
        # Fluted clear glass convex outer lens (ribbed sealed-beam glass shader in render script!)
        lens_prof = [(0.001, +0.028), (0.039, +0.025), (0.066, +0.019), (0.075, +0.013)]
        acc.add_lathe_axis(hl_c, (1, 0, 0), lens_prof, 28, MAT_HEADLAMP, P_CHASSIS, ao=0.98, mud=0.02)

        # Upper-outboard circular amber indicator inside the dark hex pocket!
        amb_c = Vector((1.372, sy * 0.678, 0.842))
        acc.add_cyl(amb_c - Vector((0.028, 0, 0)), amb_c + Vector((0.020, 0, 0)), 0.038, 0.035, 16, MAT_DARK_STEEL, P_CHASSIS, ao=0.50, mud=0.20)
        acc.add_lathe_axis(amb_c + Vector((0.016, 0, 0)), (1, 0, 0),
                           [(0.001, +0.016), (0.023, +0.013), (0.033, +0.006), (0.033, 0.0)],
                           16, MAT_AMBER, P_CHASSIS, ao=0.95, mud=0.08)

    # Twin small recessed auxiliary fog lamps tucked under center nose lip + welded steel stalks up into nose!
    for sy in (-1.0, +1.0):
        acc.add_box((1.27, sy * 0.16, 0.680), (0.050, 0.118, 0.048), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.52, mud=0.55)
        acc.add_box((1.288, sy * 0.16, 0.680), (0.012, 0.090, 0.030), MAT_ROPE, P_CHASSIS, bevel=0.004, ao=0.92, mud=0.18)
        acc.add_box((1.296, sy * 0.16, 0.680), (0.006, 0.094, 0.032), MAT_HEADLAMP, P_CHASSIS, bevel=0.003, ao=0.96, mud=0.10)
        # Welded vertical L-bracket anchoring fog lamp housing up into underside of nose fascia (zero floating!)
        acc.add_box((1.248, sy * 0.16, 0.735), (0.022, 0.042, 0.115), MAT_DARK_STEEL, P_CHASSIS, bevel=0.002, ao=0.50, mud=0.55)
        acc.add_box((1.235, sy * 0.16, 0.775), (0.068, 0.058, 0.016), MAT_DARK_STEEL, P_CHASSIS, bevel=0.002, ao=0.48, mud=0.50)

    # --- C. TAPERED GREENHOUSE: 620x390 DOOR GLASS, EXACT 195mm B-PILLAR, 540x390 REAR GLASS, RAKED TAIL! ---
    dz_g = Z_ROOF - Z_BELT  # 0.515 m
    dy_g = 0.715 - 0.575    # 0.140 m tumblehome
    len_g = math.hypot(dz_g, dy_g)
    for sy in (-1.0, +1.0):
        O_side = Vector((0.0, sy * 0.715, Z_BELT))
        ey_s = Vector((0.0, -sy * dy_g / len_g, dz_g / len_g))
        ex_use = Vector((-1.0, 0.0, 0.0)) if sy > 0 else Vector((1.0, 0.0, 0.0))
        sx_map = -1.0 if sy > 0 else +1.0

        def map_pts(pts_xv):
            out = [(sx_map * x, v) for (x, v) in pts_xv]
            area = sum(out[i][0] * out[(i + 1) % len(out)][1] - out[(i + 1) % len(out)][0] * out[i][1] for i in range(len(out)))
            return out if area > 0 else list(reversed(out))

        # 1. Wide Rectangular Door Window Frame (inner glass 620mm x 390mm! x in [-0.265, +0.365], R=65mm!)
        # Outer frame meets rear window frame cleanly at x = -0.365 (NO double overlapping slab -> ZERO B-pillar band!)
        w1_out = rounded_poly_2d(map_pts([(-0.365, 0.0), (0.53, 0.0), (0.27, len_g), (-0.365, len_g)]), 0.008, segs=5)
        w1_in  = rounded_poly_2d(map_pts([(-0.265, 0.062), (0.375, 0.062), (0.195, len_g - 0.056), (-0.265, len_g - 0.056)]), 0.062, segs=5)
        acc.add_ring_plate(O_side, ex_use, ey_s, w1_out, w1_in, -0.048, +0.004, MAT_PAINT, P_CHASSIS, bev=0.005, ao=0.90, mud=0.04)
        acc.add_tube_loop_2d(O_side, ex_use, ey_s, w1_in, 0.015, 0.013, MAT_DARK_STEEL, P_CHASSIS, z_off=0.002, ao=0.68, mud=0.02)
        glass.add_pane_loop_2d(O_side, ex_use, ey_s, w1_in, -0.010, 0.007, MAT_GLASS, P_CHASSIS)
        p_div_b = O_side + ex_use * (sx_map * 0.04) + ey_s * 0.062
        p_div_t = O_side + ex_use * (sx_map * 0.04) + ey_s * (len_g - 0.056)
        acc.add_cyl(p_div_b, p_div_t, 0.009, 0.009, 6, MAT_DARK_STEEL, P_CHASSIS, ao=0.68, mud=0.02)

        # 2. Rear Quarter Window Frame (starts seamlessly at x=-0.365 -> exact 195mm painted B-pillar [-0.460..-0.265]!)
        # Forward-raked tail: bottom ends at x=-1.33, roof ends 170mm forward at x=-1.16 (exact match to Screenshot 11.06.22 PM!)
        w2_out = rounded_poly_2d(map_pts([(-1.33, 0.0), (-0.365, 0.0), (-0.365, len_g), (-1.16, len_g)]), 0.008, segs=5)
        w2_in  = rounded_poly_2d(map_pts([(-1.01, 0.066), (-0.460, 0.066), (-0.460, len_g - 0.056), (-0.95, len_g - 0.056)]), 0.068, segs=5)
        acc.add_ring_plate(O_side, ex_use, ey_s, w2_out, w2_in, -0.048, +0.004, MAT_PAINT, P_CHASSIS, bev=0.005, ao=0.90, mud=0.04)
        acc.add_tube_loop_2d(O_side, ex_use, ey_s, w2_in, 0.016, 0.014, MAT_DARK_STEEL, P_CHASSIS, z_off=0.002, ao=0.68, mud=0.02)
        glass.add_pane_loop_2d(O_side, ex_use, ey_s, w2_in, -0.010, 0.007, MAT_GLASS, P_CHASSIS)
        p_q_b = O_side + ex_use * (sx_map * (-0.72)) + ey_s * 0.066
        p_q_t = O_side + ex_use * (sx_map * (-0.72)) + ey_s * (len_g - 0.056)
        acc.add_cyl(p_q_b, p_q_t, 0.009, 0.009, 6, MAT_DARK_STEEL, P_CHASSIS, ao=0.68, mud=0.02)

        # Wing Mirrors tucked LOWER & CLOSER matching Front view (z=1.22, y=±0.785)!
        acc.add_cyl((0.44, sy * 0.67, 1.18), (0.43, sy * 0.785, 1.18), 0.008, 0.008, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.76, mud=0.04)
        acc.add_cyl((0.43, sy * 0.785, 1.18), (0.43, sy * 0.785, 1.24), 0.008, 0.008, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.76, mud=0.04)
        acc.add_box((0.41, sy * 0.795, 1.285), (0.040, 0.110, 0.132), MAT_DARK_STEEL, P_CHASSIS, bevel=0.014, seg=2, ao=0.80, mud=0.04)

    # 3. RAKED FRONT WINDSHIELD FRAME WITH LARGE ROUNDED CORNERS (`R=82mm`) & RUBBER GASKET!
    ws_O = Vector((0.52, 0.0, Z_BELT))
    ws_up_raw = Vector((0.26 - 0.52, 0.0, Z_ROOF - Z_BELT))
    ws_len = ws_up_raw.length
    ws_ey = ws_up_raw / ws_len
    ws_ex = Vector((0.0, 1.0, 0.0))
    ws_out = rounded_poly_2d([(-0.71, 0.0), (+0.71, 0.0), (+0.575, ws_len), (-0.575, ws_len)], 0.015, segs=6)
    ws_in  = rounded_poly_2d([(-0.58, 0.055), (+0.58, 0.055), (+0.485, ws_len - 0.052), (-0.485, ws_len - 0.052)], 0.080, segs=6)
    acc.add_ring_plate(ws_O, ws_ex, ws_ey, ws_out, ws_in, -0.052, +0.008, MAT_PAINT, P_CHASSIS, bev=0.006, ao=0.90, mud=0.04)
    acc.add_tube_loop_2d(ws_O, ws_ex, ws_ey, ws_in, 0.018, 0.015, MAT_DARK_STEEL, P_CHASSIS, z_off=0.004, ao=0.68, mud=0.02)
    glass.add_pane_loop_2d(ws_O, ws_ex, ws_ey, ws_in, -0.008, 0.007, MAT_GLASS, P_CHASSIS, uv_proj="windshield")
    acc.add_box((0.28, 0.0, 1.51), (0.032, 0.160, 0.052), MAT_DARK_STEEL, P_CHASSIS, bevel=0.008, ao=0.72, mud=0.0)
    # Machined lower-cowl wiper spindle boss anchored cleanly into the bottom windshield bezel (matches scene03_jeep_sim.js wpCowl!)
    acc.add_cyl((0.506, -0.30, 1.165), (0.534, -0.30, 1.180), 0.014, 0.011, 12, MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.04)
    wp = Vector((0.29, -0.22, 1.55))
    acc.add_cyl(wp, wp + Vector((0.12, 0.24, -0.17)), 0.008, 0.006, 6, MAT_DARK_STEEL, P_WIPER, ao=0.72, mud=0.04)
    acc.add_cyl(wp + Vector((0.08, 0.14, -0.11)), wp + Vector((0.16, 0.42, -0.28)), 0.010, 0.009, 6, MAT_RUBBER, P_WIPER, ao=0.68, mud=0.04)

    # 4. SLATE-BLUE 3-RIBBED ROOF SKIN (ENDS SHORTER AT x=-1.16 FOR RAKED TAIL!) + DARK DRIP RAIL & VISOR!
    acc.add_box((-0.45, 0.0, Z_ROOF + 0.004), (1.43, 1.15, 0.034), MAT_PAINT, P_CHASSIS, bevel=0.010, ao=0.94, mud=0.02)
    for ry in (-0.30, 0.0, +0.30):
        acc.add_box((-0.46, ry, Z_ROOF + 0.024), (1.24, 0.040, 0.015), MAT_PAINT, P_CHASSIS, bevel=0.005, ao=0.96, mud=0.02)
    for sy in (-1.0, +1.0):
        acc.add_box((-0.45, sy * 0.582, Z_ROOF + 0.018), (1.48, 0.034, 0.028), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.78, mud=0.02)
    acc.add_box((0.28, 0.0, Z_ROOF + 0.016), (0.090, 1.19, 0.030), MAT_DARK_STEEL, P_CHASSIS, bevel=0.008, ao=0.78, mud=0.02)
    acc.add_box((-1.18, 0.0, Z_ROOF + 0.016), (0.055, 1.17, 0.026), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.78, mud=0.02)

    # --- D. RAKED FULL-HEIGHT SIDE-HINGED REAR DOOR (WINDOW INSIDE DOOR!) + 3-ZONE TAIL LAMPS! ---
    acc.add_box((-1.32, 0.0, 0.812), (0.09, 1.42, 0.574), MAT_PAINT, P_CHASSIS, bevel=0.010, ao=0.86, mud=mud_chassis)
    rw_O = Vector((-1.33, 0.0, Z_BELT))
    rw_up = Vector((-1.16 - (-1.33), 0.0, Z_ROOF - Z_BELT))  # 170mm authentic forward rake!
    rw_len = rw_up.length
    rw_ey = rw_up / rw_len
    rw_ex = Vector((0.0, -1.0, 0.0))
    rw_out = rounded_poly_2d([(-0.71, 0.0), (+0.71, 0.0), (+0.575, rw_len), (-0.575, rw_len)], 0.015, segs=6)
    rw_in  = rounded_poly_2d([(-0.36, 0.068), (+0.36, 0.068), (+0.34, rw_len - 0.060), (-0.34, rw_len - 0.060)], 0.066, segs=6)
    acc.add_ring_plate(rw_O, rw_ex, rw_ey, rw_out, rw_in, -0.052, +0.008, MAT_PAINT, P_CHASSIS, bev=0.006, ao=0.88, mud=0.08)
    acc.add_tube_loop_2d(rw_O, rw_ex, rw_ey, rw_in, 0.016, 0.014, MAT_DARK_STEEL, P_CHASSIS, z_off=0.004, ao=0.68, mud=0.05)
    glass.add_pane_loop_2d(rw_O, rw_ex, rw_ey, rw_in, -0.008, 0.007, MAT_GLASS, P_CHASSIS)
    acc.add_cyl((-1.23, +0.24, 1.48), (-1.27, -0.10, 1.35), 0.007, 0.006, 6, MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.05)

    # FULL-HEIGHT SIDE-HINGED REAR DOOR SHUT-LINE REVEAL wrapping from lower sill (z=0.58) ALL THE WAY UP around rear glass (z=1.56)!
    # Left & right vertical/raked shut-line grooves at y = ±0.435 + bottom & top grooves!
    for sy in (-1.0, +1.0):
        # Lower vertical jamb groove (z=0.60..1.10)
        acc.add_box((-1.366, sy * 0.44, 0.85), (0.012, 0.010, 0.51), MAT_DARK_STEEL, P_CHASSIS, ao=0.35, mud=0.45)
        # Upper raked jamb groove following rear wall slope all the way to roof header!
        p_j0 = Vector((-1.345, sy * 0.44, Z_BELT))
        p_j1 = Vector((-1.185, sy * 0.43, Z_ROOF - 0.03))
        acc.add_cyl(p_j0, p_j1, 0.006, 0.006, 6, MAT_DARK_STEEL, P_CHASSIS, ao=0.35, mud=0.25)
    acc.add_box((-1.366, 0.0, 0.60), (0.012, 0.89, 0.010), MAT_DARK_STEEL, P_CHASSIS, ao=0.35, mud=0.65)
    acc.add_box((-1.185, 0.0, Z_ROOF - 0.03), (0.012, 0.87, 0.010), MAT_DARK_STEEL, P_CHASSIS, ao=0.35, mud=0.10)
    # Twin external strap hinges on right side of full-height rear door (-Y, lower z=0.70 + upper z=1.28!) + left handle (+Y)!
    acc.add_box((-1.382, -0.44, 0.70), (0.032, 0.090, 0.048), MAT_DARK_STEEL, P_CHASSIS, bevel=0.005, ao=0.72, mud=0.35)
    acc.add_box((-1.285, -0.44, 1.28), (0.032, 0.090, 0.048), MAT_DARK_STEEL, P_CHASSIS, bevel=0.005, ao=0.72, mud=0.15)
    acc.add_box((-1.380, +0.34, 0.96), (0.030, 0.125, 0.034), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.74, mud=0.25)

    # 3-ZONE VERTICAL TAIL LAMPS: AMBER (TOP) / RED (MID) / CLEAR WHITE REVERSE (BOTTOM)!
    for sy in (-1.0, +1.0):
        acc.add_box((-1.365, sy * 0.59, 0.76), (0.052, 0.124, 0.240), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.65, mud=0.45)
        acc.add_box((-1.388, sy * 0.59, 0.825), (0.015, 0.092, 0.072), MAT_AMBER, P_CHASSIS, bevel=0.003, ao=0.95, mud=0.15)
        acc.add_box((-1.388, sy * 0.59, 0.742), (0.015, 0.092, 0.074), MAT_TAILLIGHT, P_CHASSIS, bevel=0.003, ao=0.95, mud=0.18)
        acc.add_box((-1.388, sy * 0.59, 0.675), (0.015, 0.092, 0.038), MAT_CHROME, P_CHASSIS, bevel=0.002, ao=0.92, mud=0.22)
        acc.add_box((-1.345, sy * 0.69, 0.34), (0.016, 0.24, 0.21), MAT_RUBBER, P_CHASSIS, bevel=0.003, ao=0.62, mud=0.95)
        acc.add_box((0.475, sy * 0.68, 0.36), (0.016, 0.22, 0.19), MAT_RUBBER, P_CHASSIS, bevel=0.003, ao=0.62, mud=0.95)

    # Compact flush rear bumper beam w/ twin recovery D-shackles
    acc.add_box((-1.37, 0.0, 0.54), (0.090, 1.44, 0.080), MAT_DARK_STEEL, P_CHASSIS, bevel=0.008, ao=0.74, mud=0.78)
    for sy in (-1.0, +1.0):
        acc.add_box((-1.42, sy * 0.44, 0.53), (0.042, 0.024, 0.052), MAT_DARK_STEEL, P_CHASSIS, bevel=0.004, ao=0.70, mud=0.75)
        acc.add_cyl((-1.435, sy * 0.44, 0.51), (-1.435, sy * 0.44, 0.47), 0.012, 0.012, 8, MAT_ALUMINUM, P_CHASSIS, ao=0.84, mud=0.70)

    # --- E. LEGIBLE CHASSIS, OPEN ROLLER-FAIRLEAD WINCH (ZERO BOX BEAM!) & FINNED E-DRIVE ---
    acc.add_box((0.0, 0.0, 0.49), (1.28, 1.22, 0.042), MAT_DARK_STEEL, P_CHASSIS, ao=0.55, mud=0.82)
    for sy in (-1.0, +1.0):
        acc.add_box((0.0, sy * 0.30, 0.440), (2.48, 0.066, 0.084), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.60, mud=0.78)
        acc.add_box((0.92, sy * 0.35, 0.66), (0.125, 0.095, 0.24), MAT_DARK_STEEL, P_CHASSIS, bevel=0.008, ao=0.68, mud=0.58)
        acc.add_cyl((0.92, sy * 0.365, 0.78), (0.92, sy * 0.365, 0.80), 0.050, 0.046, 12, MAT_ALUMINUM, P_CHASSIS, ao=0.84, mud=0.40)
        acc.add_box((-0.95, sy * 0.45, 0.66), (0.11, 0.095, 0.16), MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.65, mud=0.65)
    for cx in (-1.22, -0.70, -0.22, 0.28, 0.68, 1.18):
        acc.add_box((cx, 0.0, 0.440), (0.070, 0.60, 0.064), MAT_DARK_STEEL, P_CHASSIS, bevel=0.005, ao=0.58, mud=0.82)
    acc.add_box((0.18, 0.0, 0.395), (0.44, 0.36, 0.105), MAT_ALUMINUM, P_CHASSIS, bevel=0.012, ao=0.68, mud=0.84)
    for sy in (-1.0, +1.0):
        acc.add_box((-0.44, sy * 0.21, 0.415), (0.56, 0.23, 0.080), MAT_DARK_STEEL, P_CHASSIS, bevel=0.008, ao=0.62, mud=0.86)
    acc.add_cyl((-0.24, -0.22, 0.335), (+0.28, -0.22, 0.335), 0.056, 0.056, 16, MAT_ROPE, P_CHASSIS, ao=0.72, mud=0.80)
    acc.add_cyl((-0.52, -0.22, 0.350), (-0.24, -0.22, 0.335), 0.022, 0.022, 10, MAT_ROPE, P_CHASSIS, ao=0.68, mud=0.85)
    acc.add_cyl((+0.28, -0.22, 0.335), (+0.52, -0.18, 0.375), 0.022, 0.022, 10, MAT_ROPE, P_CHASSIS, ao=0.68, mud=0.85)

    # OPEN TUBULAR WINCH DRUM + 4 CHROME ROLLER FAIRLEAD BARS + BOLTED STEEL WINCH CRADLE PLATE!
    # Solid steel winch mounting tray bolted across both front ladder rails (z=0.482) -> zero floating winch!
    acc.add_box((1.175, 0.0, 0.494), (0.21, 0.66, 0.024), MAT_DARK_STEEL, P_CHASSIS, bevel=0.004, ao=0.58, mud=0.72)
    for sy in (-1.0, +1.0):
        # Twin frame-rail gussets + winch motor side stanchions cradling winch housings
        acc.add_box((1.175, sy * 0.295, 0.468), (0.18, 0.072, 0.036), MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.56, mud=0.76)
        acc.add_box((1.170, sy * 0.185, 0.532), (0.125, 0.024, 0.068), MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.60, mud=0.68)
        # Fairlead mounting ears tying 4-bar roller frame cleanly down into cradle plate
        acc.add_box((1.255, sy * 0.155, 0.515), (0.026, 0.026, 0.044), MAT_DARK_STEEL, P_CHASSIS, bevel=0.002, ao=0.62, mud=0.64)
    # Spooled synthetic grey winch drum clearly visible between twin side motor/gear housings!
    acc.add_cyl((1.17, -0.14, 0.565), (1.17, +0.14, 0.565), 0.054, 0.054, 18, MAT_ROPE, P_CHASSIS, ao=0.78, mud=0.45)
    acc.add_cyl((1.17, -0.24, 0.565), (1.17, -0.14, 0.565), 0.062, 0.062, 14, MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.55)
    acc.add_cyl((1.17, +0.14, 0.565), (1.17, +0.23, 0.565), 0.060, 0.060, 14, MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.55)
    # 4 crisp metallic roller fairlead bars right ahead of drum (exact match to Screenshot 11.06.28 PM!)
    acc.add_cyl((1.255, -0.15, 0.595), (1.255, +0.15, 0.595), 0.012, 0.012, 10, MAT_ALUMINUM, P_CHASSIS, ao=0.88, mud=0.35)
    acc.add_cyl((1.255, -0.15, 0.535), (1.255, +0.15, 0.535), 0.012, 0.012, 10, MAT_ALUMINUM, P_CHASSIS, ao=0.88, mud=0.35)
    acc.add_cyl((1.255, -0.15, 0.525), (1.255, -0.15, 0.605), 0.012, 0.012, 10, MAT_ALUMINUM, P_CHASSIS, ao=0.88, mud=0.35)
    acc.add_cyl((1.255, +0.15, 0.525), (1.255, +0.15, 0.605), 0.012, 0.012, 10, MAT_ALUMINUM, P_CHASSIS, ao=0.88, mud=0.35)
    # Orange winch hook isolator bolted cleanly onto right fairlead housing
    acc.add_box((1.245, +0.205, 0.565), (0.044, 0.046, 0.038), MAT_HV_ORANGE, P_CHASSIS, bevel=0.005, ao=0.88, mud=0.30)

    # Shortened ribbed cast-aluminum front skid + welded steel frame struts + finned front e-drive + steering rack!
    skid_rot = Matrix.Rotation(math.radians(-28.0), 3, "Y")
    acc.add_box((1.14, 0.0, 0.375), (0.28, 0.40, 0.018), MAT_ALUMINUM, P_CHASSIS, rot_mat=skid_rot, bevel=0.003, ao=0.80, mud=0.78)
    for ry in (-0.14, -0.045, +0.045, +0.14):
        acc.add_box((1.14, ry, 0.365), (0.26, 0.016, 0.018), MAT_ALUMINUM, P_CHASSIS, rot_mat=skid_rot, bevel=0.002, ao=0.76, mud=0.82)
    for sy in (-1.0, +1.0):
        # Twin steel mounting struts anchoring skid plate directly into front crossmember & frame rails
        acc.add_cyl((1.20, sy * 0.16, 0.422), (1.18, sy * 0.24, 0.440), 0.016, 0.016, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.62, mud=0.78)
        acc.add_cyl((1.03, sy * 0.16, 0.328), (0.98, sy * 0.22, 0.415), 0.016, 0.016, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.62, mud=0.78)
    acc.add_box((0.91, 0.0, 0.435), (0.26, 0.30, 0.20), MAT_ALUMINUM, P_CHASSIS, bevel=0.018, ao=0.66, mud=0.72)
    for fi in range(-3, 4):
        acc.add_box((0.91, fi * 0.034, 0.340), (0.22, 0.009, 0.028), MAT_ALUMINUM, P_CHASSIS, ao=0.58, mud=0.78)
    acc.add_cyl((1.066, -0.245, 0.376), (1.066, +0.245, 0.376), 0.026, 0.026, 12, MAT_DARK_STEEL, P_CHASSIS, ao=0.64, mud=0.72)
    for sy in (-1.0, +1.0):
        acc.add_cyl((1.066, sy * 0.19, 0.376), (1.066, sy * 0.28, 0.376), 0.031, 0.022, 10, MAT_RUBBER, P_CHASSIS, ao=0.58, mud=0.78)
        # Rack mounting clamps up into ladder rails
        acc.add_cyl((1.066, sy * 0.23, 0.382), (1.066, sy * 0.29, 0.438), 0.016, 0.016, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.60, mud=0.76)
    # Routed HV orange conduit tucked tightly along top/rear of front e-drive into chassis tunnel (zero dangling loop!)
    acc.add_cyl((0.84, -0.10, 0.48), (0.78, -0.18, 0.48), 0.013, 0.013, 8, MAT_HV_ORANGE, P_CHASSIS, ao=0.84, mud=0.40)
    acc.add_cyl((0.78, -0.18, 0.48), (0.68, -0.22, 0.46), 0.013, 0.013, 8, MAT_HV_ORANGE, P_CHASSIS, ao=0.84, mud=0.40)

    # --- F. RIGHT-HAND-DRIVE (UK) CABIN INTERIOR (DARK CHARCOAL — ZERO OLIVE BLEED THROUGH ARCHES!) ---
    acc.add_box((0.35, 0.0, 1.03), (0.25, 1.18, 0.12), MAT_INTERIOR, P_CHASSIS, bevel=0.012, ao=0.66, mud=0.0)
    acc.add_box((0.31, -0.32, 1.13), (0.16, 0.32, 0.09), MAT_INTERIOR, P_CHASSIS, bevel=0.010, ao=0.72, mud=0.0)
    acc.add_cyl((0.37, -0.32, 1.05), (0.19, -0.32, 1.16), 0.024, 0.022, 10, MAT_DARK_STEEL, P_CHASSIS, ao=0.68, mud=0.0)
    sw_c = Vector((0.17, -0.32, 1.17))
    sw_n = Vector((-0.88, 0.0, 0.47)).normalized()
    sw_u = Vector((0.0, 1.0, 0.0))
    sw_v = sw_n.cross(sw_u).normalized()
    # Steering wheel rim, 3 spokes & center horn boss on live articulated P_STEER_WHEEL (Part 34)!
    for si in range(20):
        a0, a1 = si / 20.0 * 2 * math.pi, (si + 1) / 20.0 * 2 * math.pi
        acc.add_cyl(sw_c + (sw_u * math.cos(a0) + sw_v * math.sin(a0)) * 0.16,
                    sw_c + (sw_u * math.cos(a1) + sw_v * math.sin(a1)) * 0.16,
                    0.0145, 0.0145, 6, MAT_INTERIOR, P_STEER_WHEEL, ao=0.74, mud=0.0)
    # 3 rugged off-road spokes (9 o'clock, 3 o'clock, 6 o'clock) + center horn pad
    for sp_ang in (0.0, math.pi, 1.5 * math.pi):
        p_rim = sw_c + (sw_u * math.cos(sp_ang) + sw_v * math.sin(sp_ang)) * 0.155
        acc.add_cyl(sw_c + sw_n * 0.012, p_rim, 0.012, 0.009, 6, MAT_DARK_STEEL, P_STEER_WHEEL, ao=0.72, mud=0.0)
    acc.add_cyl(sw_c - sw_n * 0.018, sw_c + sw_n * 0.022, 0.044, 0.040, 12, MAT_INTERIOR, P_STEER_WHEEL, ao=0.76, mud=0.0)
    # --- Sculpted 4-Seat 2046 Highland Off-Road Utility Interior (2 Front Buckets + 2 Rear Stadium Seats + Console & Roll Hoop) ---
    def add_offroad_seat(x_pan, y_c, z_pan, is_rear=False):
        """Well-designed bolstered utilitarian off-road seat: tubular frame, sculpted thigh bolsters,
        4-rib stitched backrest, lateral shoulder bolsters, twin alloy headrest posts & contoured headrest."""
        w_pan = 0.41 if not is_rear else 0.39
        l_pan = 0.42 if not is_rear else 0.38
        recl_deg = -11.5 if not is_rear else -9.5
        R_back = Matrix.Rotation(math.radians(recl_deg), 3, "Y")
        R_pan  = Matrix.Rotation(math.radians(-4.5), 3, "Y")

        # 1. Under-seat steel slide rails & tubular pedestal brackets
        z_floor = 0.52 if not is_rear else 0.56
        for dy_r in (-0.15, +0.15):
            acc.add_box((x_pan, y_c + dy_r, z_floor + 0.025), (l_pan * 0.88, 0.024, 0.032), MAT_DARK_STEEL, P_CHASSIS, bevel=0.004, ao=0.52, mud=0.0)
            for dx_f in (-l_pan * 0.34, +l_pan * 0.32):
                acc.add_cyl((x_pan + dx_f, y_c + dy_r, z_floor + 0.03), (x_pan + dx_f, y_c + dy_r, z_pan - 0.04),
                            0.011, 0.011, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.54, mud=0.0)

        # 2. Contoured seat base cushion + rounded front knee bolster + raised side thigh bolsters
        acc.add_box((x_pan, y_c, z_pan), (l_pan, w_pan * 0.78, 0.088), MAT_INTERIOR, P_CHASSIS, rot_mat=R_pan, bevel=0.018, seg=2, ao=0.66, mud=0.0)
        acc.add_cyl((x_pan + l_pan * 0.46, y_c - w_pan * 0.44, z_pan + 0.012),
                    (x_pan + l_pan * 0.46, y_c + w_pan * 0.44, z_pan + 0.012),
                    0.046, 0.046, 10, MAT_INTERIOR, P_CHASSIS, ao=0.70, mud=0.0)
        for sy_b in (-1.0, +1.0):
            acc.add_box((x_pan - 0.01, y_c + sy_b * (w_pan * 0.41), z_pan + 0.030), (l_pan * 0.94, 0.086, 0.098),
                        MAT_INTERIOR, P_CHASSIS, rot_mat=R_pan, bevel=0.020, seg=2, ao=0.68, mud=0.0)

        # 3. Reclined backrest spine (rugged rear dark-steel shell + 4 horizontal pleated ribs + sculpted side bolsters!)
        h_back = 0.50 if not is_rear else 0.47
        x_hinge = x_pan - l_pan * 0.44
        z_hinge = z_pan + 0.035
        back_up = R_back @ Vector((0.0, 0.0, 1.0))
        back_fw = R_back @ Vector((1.0, 0.0, 0.0))
        p_back_c = Vector((x_hinge, y_c, z_hinge)) + back_up * (h_back * 0.52)

        # Molded rear backing shell & exposed tubular side-frame ribs (reads cleanly through rear glass!)
        acc.add_box(p_back_c - back_fw * 0.034, (0.044, w_pan * 0.92, h_back * 0.96),
                    MAT_DARK_STEEL, P_CHASSIS, rot_mat=R_back, bevel=0.014, seg=2, ao=0.64, mud=0.0)
        # 4 horizontal stitched-pleat backrest cushions
        for ri in range(4):
            frac = 0.17 + ri * 0.22
            p_rib = Vector((x_hinge, y_c, z_hinge)) + back_up * (h_back * frac) + back_fw * 0.012
            acc.add_box(p_rib, (0.068, w_pan * 0.68, h_back * 0.195),
                        MAT_INTERIOR, P_CHASSIS, rot_mat=R_back, bevel=0.014, seg=2, ao=0.68 + ri * 0.02, mud=0.0)
        # Sculpted lateral rib & shoulder bolsters (tapered slightly toward shoulders)
        for sy_b in (-1.0, +1.0):
            p_bol = p_back_c + Vector((0.0, sy_b * (w_pan * 0.40), 0.0)) + back_fw * 0.022
            acc.add_box(p_bol, (0.095, 0.088, h_back * 0.94),
                        MAT_INTERIOR, P_CHASSIS, rot_mat=R_back, bevel=0.022, seg=2, ao=0.72, mud=0.0)
            # Side recliner hinge puck
            acc.add_cyl((x_hinge, y_c + sy_b * (w_pan * 0.50), z_hinge),
                        (x_hinge, y_c + sy_b * (w_pan * 0.54), z_hinge),
                        0.026, 0.024, 10, MAT_DARK_STEEL, P_CHASSIS, ao=0.62, mud=0.0)

        # 4. Twin brushed-steel headrest posts + contoured bevelled off-road headrest!
        p_top = Vector((x_hinge, y_c, z_hinge)) + back_up * (h_back + 0.01)
        for dy_p in (-0.062, +0.062):
            p0_p = p_top + Vector((0.0, dy_p, 0.0)) - back_fw * 0.008
            p1_p = p0_p + back_up * 0.095
            acc.add_cyl(p0_p, p1_p, 0.0075, 0.0075, 8, MAT_ALUMINUM, P_CHASSIS, ao=0.84, mud=0.0)
        p_hr = p_top + back_up * 0.125 + back_fw * 0.010
        acc.add_box(p_hr, (0.082, 0.215, 0.145), MAT_INTERIOR, P_CHASSIS, rot_mat=R_back, bevel=0.022, seg=2, ao=0.78, mud=0.0)
        acc.add_box(p_hr - back_fw * 0.028, (0.034, 0.185, 0.115), MAT_DARK_STEEL, P_CHASSIS, rot_mat=R_back, bevel=0.010, ao=0.68, mud=0.0)

    # Front Row: RHD Driver (y = -0.32) & Passenger (y = +0.32)
    add_offroad_seat(-0.12, -0.32, 0.71, is_rear=False)
    add_offroad_seat(-0.12, +0.32, 0.71, is_rear=False)
    # Rear Row: 2 Raised Stadium Utility Seats (visible cleanly through rear quarter windows & rear door glass!)
    add_offroad_seat(-0.74, -0.31, 0.75, is_rear=True)
    add_offroad_seat(-0.74, +0.31, 0.75, is_rear=True)

    # Center console tunnel, gear lever, low-range 4WD lever, handbrake & passenger dash grab handle!
    acc.add_box((0.02, 0.0, 0.65), (0.64, 0.18, 0.19), MAT_INTERIOR, P_CHASSIS, bevel=0.014, ao=0.62, mud=0.0)
    acc.add_box((-0.14, 0.0, 0.77), (0.30, 0.17, 0.06), MAT_INTERIOR, P_CHASSIS, bevel=0.016, ao=0.68, mud=0.0)
    # Main gear shifter & 4WD low-range lever
    acc.add_cyl((0.18, -0.02, 0.74), (0.14, -0.02, 0.94), 0.008, 0.007, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.72, mud=0.0)
    acc.add_cyl((0.14, -0.02, 0.93), (0.132, -0.02, 0.975), 0.020, 0.016, 10, MAT_INTERIOR, P_CHASSIS, ao=0.78, mud=0.0)
    acc.add_cyl((0.14, +0.045, 0.74), (0.11, +0.045, 0.87), 0.007, 0.006, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.70, mud=0.0)
    acc.add_cyl((0.11, +0.045, 0.86), (0.105, +0.045, 0.895), 0.016, 0.014, 8, MAT_ALUMINUM, P_CHASSIS, ao=0.84, mud=0.0)
    # Passenger dashboard off-road grab handle
    acc.add_cyl((0.24, +0.16, 1.07), (0.24, +0.48, 1.07), 0.013, 0.013, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.74, mud=0.0)
    for dy_g in (+0.16, +0.48):
        acc.add_cyl((0.32, dy_g, 1.06), (0.24, dy_g, 1.07), 0.011, 0.011, 6, MAT_DARK_STEEL, P_CHASSIS, ao=0.70, mud=0.0)

    # Interior B-Pillar Roll Hoop (structural tubular bar framing front/rear cabin cleanly through windows!)
    for sy_r in (-1.0, +1.0):
        acc.add_cyl((-0.41, sy_r * 0.62, 0.62), (-0.41, sy_r * 0.56, 1.12), 0.020, 0.020, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.64, mud=0.0)
        acc.add_cyl((-0.41, sy_r * 0.56, 1.12), (-0.41, sy_r * 0.50, 1.53), 0.020, 0.020, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.66, mud=0.0)
    acc.add_cyl((-0.41, -0.50, 1.53), (-0.41, +0.50, 1.53), 0.020, 0.020, 8, MAT_DARK_STEEL, P_CHASSIS, ao=0.68, mud=0.0)
    # Rear luggage step behind the 2 rear seats (tucked neatly before rear door!)
    acc.add_box((-1.14, 0.0, 0.67), (0.22, 1.06, 0.14), MAT_INTERIOR, P_CHASSIS, bevel=0.010, ao=0.58, mud=0.0)


# =============================================================================
# 2. Chunky 255/70R15 Mud-Terrain Tire + Lathe Deep-Dish Olive Stamped Steelie!
# =============================================================================
def build_wheel_at_hub(acc: MeshAcc, hub_pos: Vector, part_id: int, side_sign: float,
                       R_tire: float = 0.3465, width: float = 0.252, include_rotor: bool = True):
    """Chunky 255mm mud-terrain tire (20mm silhouette-breaking shoulder lugs!) +
    smooth lathe-revolved deep-dish 15x7J olive-drab stamped steelie matching Screenshot 11.06.22 PM.png!"""
    R_rim = 0.1905  # Exact 15-inch bead seat radius (381 mm dia!)
    hw = 0.5 * width
    n_seg = 48

    # 1. Rounded inflated mud-terrain carcass (710mm unloaded visual OD matching side ref ~712mm, 8.5mm static squish at R_tire=346.5mm!)
    R_vis = R_tire + 0.0085
    R_carc = R_vis - 0.011
    prof = [
        (R_rim - 0.004, -hw * 0.70),
        (R_rim + 0.014, -hw * 0.86),
        (R_rim + 0.064, -hw * 0.99),
        (R_carc - 0.026, -hw * 0.94),
        (R_carc - 0.007, -hw * 0.74),
        (R_carc,          0.0),
        (R_carc - 0.007, +hw * 0.74),
        (R_carc - 0.026, +hw * 0.94),
        (R_rim + 0.064, +hw * 0.99),
        (R_rim + 0.014, +hw * 0.86),
        (R_rim - 0.004, +hw * 0.70),
    ]
    acc.add_lathe_axis(hub_pos, (0, 1, 0), prof, n_seg, MAT_RUBBER, part_id, ao=0.76, mud=lambda p: 0.84, smooth=True)

    # 2. 26 tightly-pitched chamfered mud-terrain tread blocks (curved shoulder wrap, ZERO sawblade cubes!)
    n_lugs = 26
    for li in range(n_lugs):
        for row_y, phase, lx_sz, ly_sz, lz_sz, tilt_a in [
            (-hw * 0.66, 0.00, 0.064, 0.076, 0.020, +16.0),
            (+hw * 0.66, 0.50, 0.064, 0.076, 0.020, -16.0),
            (-hw * 0.21, 0.25, 0.058, 0.068, 0.017,  +4.0),
            (+hw * 0.21, 0.75, 0.058, 0.068, 0.017,  -4.0),
        ]:
            th = (li + phase) / n_lugs * 2.0 * math.pi
            r_c = R_vis - 0.009
            c = Vector((hub_pos.x + r_c * math.cos(th), hub_pos.y + row_y, hub_pos.z + r_c * math.sin(th)))
            rot_m = Matrix.Rotation(-th, 3, "Y") @ Matrix.Rotation(math.radians(tilt_a), 3, "X")
            acc.add_box(c, (lz_sz, ly_sz, lx_sz), MAT_RUBBER, part_id, rot_mat=rot_m, bevel=0.005, ao=0.66, mud=0.95)

    # 3. Lathe-revolved deep-dish 15x7J olive-drab stamped steelie (EXACT match to Screenshot 11.06.22 PM.png!)
    # Smooth stepped concentric rim lip -> deep concave olive dish -> raised stepped center hub boss -> 5 hex lugs + cap!
    out_s = side_sign  # +1 left (+Y), -1 right (-Y)
    rim_prof = [
        (R_rim + 0.011, out_s * hw * 0.74),  # outer rolled flange lip
        (R_rim + 0.004, out_s * hw * 0.78),
        (R_rim - 0.006, out_s * hw * 0.72),
        (R_rim - 0.016, out_s * hw * 0.54),  # deep dish step
        (R_rim - 0.036, out_s * hw * 0.22),  # deep concave olive dish wall!
        (0.118,         out_s * hw * 0.14),  # inner circular dish step ring
        (0.105,         out_s * hw * 0.26),  # raised stamped hub pad
        (0.046,         out_s * hw * 0.28),  # lug bolt circle land
        (0.046,         out_s * hw * 0.16),
        (0.001,         out_s * hw * 0.16),
    ]
    # Close inner barrel cleanly
    inner_barrel = [
        (R_rim + 0.010, -out_s * hw * 0.74),
        (R_rim - 0.008, -out_s * hw * 0.70),
        (R_rim - 0.014,  out_s * hw * 0.50),
        (R_rim + 0.004,  out_s * hw * 0.74),
    ]
    acc.add_lathe_axis(hub_pos, (0, 1, 0), rim_prof, 48, MAT_OLIVE_RIM, part_id, ao=0.82, mud=0.48, smooth=True)
    acc.add_lathe_axis(hub_pos, (0, 1, 0), inner_barrel, 36, MAT_OLIVE_RIM, part_id, ao=0.68, mud=0.62, smooth=True)

    # Central domed 4x4 locking hub cap + 5 crisp hex lug nuts on 139.7mm PCD!
    cap_y0 = out_s * hw * 0.26
    cap_prof = [
        (0.044, cap_y0),
        (0.042, cap_y0 + out_s * 0.042),
        (0.034, cap_y0 + out_s * 0.064),
        (0.020, cap_y0 + out_s * 0.072),
        (0.001, cap_y0 + out_s * 0.074),
    ]
    acc.add_lathe_axis(hub_pos, (0, 1, 0), cap_prof, 20, MAT_DARK_STEEL, part_id, ao=0.80, mud=0.38, smooth=True)
    for ni in range(5):
        th = ni / 5.0 * 2.0 * math.pi
        nc = hub_pos + Vector((0.072 * math.cos(th), cap_y0 - out_s * 0.004, 0.072 * math.sin(th)))
        acc.add_cyl(nc, nc + Vector((0, out_s * 0.022, 0)), 0.010, 0.009, 6, MAT_CHROME, part_id, cap=True, ao=0.88, mud=0.25, smooth=False)

    # 4. 260mm Vented Steel Brake Rotor inside front hub
    if include_rotor:
        acc.add_cyl(hub_pos - Vector((0, out_s * 0.055, 0)), hub_pos - Vector((0, out_s * 0.080, 0)),
                    0.132, 0.132, 28, MAT_CHROME, part_id, cap=True, ao=0.72, mud=0.32)


# =============================================================================
# 3. Exposed Double-Wishbone + 95mm Portal Front & Rigid Portal Rear Suspension!
# =============================================================================
def build_suspension(acc: MeshAcc, kin: dict):
    hp_fl = kin["hardpoints"]["front_left"]
    hp_r = kin["hardpoints"]["rear"]
    R_tire = float(hp_fl["hub"][2])

    for side, base_id in [(+1, P_FL_LCA), (-1, P_FR_LCA)]:
        def mp(k):
            v = hp_fl[k]
            return Vector((v[0], side * v[1], v[2]))

        hub, cv_in, cv_o = mp("hub"), mp("cv_in"), mp("cv_out")
        lca_f, lca_r, lca_b = mp("lca_f"), mp("lca_r"), mp("lca_bj")
        uca_f, uca_r, uca_b = mp("uca_f"), mp("uca_r"), mp("uca_bj")
        r_in, tie_o = mp("rack_in"), mp("tie_out")
        sh_lo, sh_hi = mp("shock_lo"), mp("shock_hi")
        p_lca, p_uca, p_up, p_whl, p_tie, p_cv, p_sbar, p_spis, p_coil = range(base_id, base_id + 9)

        # 0. Welded Steel Frame Clevis Towers & Brackets on P_CHASSIS (zero hovering LCA/UCA/shock pivots!)
        # Lower Control Arm frame drop brackets connecting ladder rail (y=side*0.30, z=0.44) down to lca_f & lca_r
        for lp in (lca_f, lca_r):
            acc.add_box((lp.x, side * 0.275, 0.5 * (lp.z + 0.44)), (0.072, 0.082, abs(0.44 - lp.z) + 0.045),
                        MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.62, mud=0.76)
            acc.add_cyl(lp - Vector((0.044, 0, 0)), lp + Vector((0.044, 0, 0)), 0.014, 0.014, 10, MAT_CHROME, P_CHASSIS, ao=0.78, mud=0.55)
        # Upper Control Arm double-shear frame clevis towers rising cleanly from ladder rail (z=0.46) up to uca_f & uca_r!
        for up in (uca_f, uca_r):
            h_tow = (up.z + 0.025) - 0.445
            acc.add_box((up.x, side * 0.312, 0.445 + 0.5 * h_tow), (0.068, 0.064, h_tow),
                        MAT_DARK_STEEL, P_CHASSIS, bevel=0.004, ao=0.64, mud=0.64)
            # Twin clevis ears straddling the UCA bushing + chrome pivot bolt
            for dx in (-0.032, +0.032):
                acc.add_box((up.x + dx, up.y, up.z), (0.012, 0.056, 0.056),
                            MAT_DARK_STEEL, P_CHASSIS, bevel=0.002, ao=0.66, mud=0.62)
            acc.add_cyl(up - Vector((0.042, 0, 0)), up + Vector((0.042, 0, 0)), 0.011, 0.011, 10, MAT_CHROME, P_CHASSIS, ao=0.80, mud=0.50)
        # Reinforced front coilover upper tower gusset tying shock_hi directly into ladder rail & body mount!
        acc.add_box((sh_hi.x, side * 0.335, 0.5 * (0.45 + sh_hi.z)), (0.115, 0.105, (sh_hi.z - 0.45) + 0.02),
                    MAT_DARK_STEEL, P_CHASSIS, bevel=0.006, ao=0.66, mud=0.58)
        acc.add_cyl(sh_hi - Vector((0, 0, 0.018)), sh_hi + Vector((0, 0, 0.024)), 0.054, 0.050, 14, MAT_ALUMINUM, P_CHASSIS, ao=0.84, mud=0.40)

        # 1. Heavy Tubular Lower Control Arm + Clevis Bushings + Lower Shock Clevis!
        acc.add_cyl(lca_f, lca_b, 0.022, 0.020, 12, MAT_DARK_STEEL, p_lca, ao=0.76, mud=0.72)
        acc.add_cyl(lca_r, lca_b, 0.022, 0.020, 12, MAT_DARK_STEEL, p_lca, ao=0.76, mud=0.72)
        acc.add_cyl(lca_f.lerp(lca_b, 0.60), lca_r.lerp(lca_b, 0.60), 0.017, 0.017, 10, MAT_DARK_STEEL, p_lca, ao=0.72, mud=0.75)
        acc.add_cyl(lca_f - Vector((0.026, 0, 0)), lca_f + Vector((0.026, 0, 0)), 0.026, 0.026, 12, MAT_ALUMINUM, p_lca, ao=0.80, mud=0.65)
        acc.add_cyl(lca_r - Vector((0.026, 0, 0)), lca_r + Vector((0.026, 0, 0)), 0.026, 0.026, 12, MAT_ALUMINUM, p_lca, ao=0.80, mud=0.65)
        # Welded clevis bracket directly cradling sh_lo (zero floating spring perch!)
        acc.add_box(sh_lo - Vector((0, 0, 0.012)), (0.056, 0.054, 0.044), MAT_DARK_STEEL, p_lca, bevel=0.004, ao=0.74, mud=0.70)

        # 2. Arched Coil-Over-Clearance Tubular Upper Control Arm (UCA) — bows cleanly AROUND coilover (ZERO spring clash!)
        p_uf_elbow = Vector((uca_f.x + 0.030, side * 0.445, 0.558))
        p_ur_elbow = Vector((uca_r.x - 0.030, side * 0.445, 0.574))
        acc.add_cyl(uca_f, p_uf_elbow, 0.016, 0.015, 10, MAT_DARK_STEEL, p_uca, ao=0.78, mud=0.58)
        acc.add_cyl(p_uf_elbow, uca_b, 0.015, 0.015, 10, MAT_DARK_STEEL, p_uca, ao=0.78, mud=0.58)
        acc.add_cyl(uca_r, p_ur_elbow, 0.016, 0.015, 10, MAT_DARK_STEEL, p_uca, ao=0.78, mud=0.58)
        acc.add_cyl(p_ur_elbow, uca_b, 0.015, 0.015, 10, MAT_DARK_STEEL, p_uca, ao=0.78, mud=0.58)
        # Forged upper ball-joint housing ring at uca_b (zero mid-arm crossbar piercing the coil spring!)
        acc.add_cyl(uca_b - Vector((0, 0, 0.020)), uca_b + Vector((0, 0, 0.022)), 0.026, 0.024, 12, MAT_DARK_STEEL, p_uca, ao=0.76, mud=0.55)
        acc.add_cyl(uca_f - Vector((0.022, 0, 0)), uca_f + Vector((0.022, 0, 0)), 0.022, 0.022, 10, MAT_ALUMINUM, p_uca, ao=0.80, mud=0.55)
        acc.add_cyl(uca_r - Vector((0.022, 0, 0)), uca_r + Vector((0.022, 0, 0)), 0.022, 0.022, 10, MAT_ALUMINUM, p_uca, ao=0.80, mud=0.55)

        # 3. Cast-Aluminum 95mm Portal Drop Gear Box + Kingpin Upright + Steering Arm + 2-Piston Caliper!
        p_top = Vector((hub.x, hub.y - side * 0.112, hub.z + 0.095))
        p_bot = Vector((hub.x, hub.y - side * 0.112, hub.z))
        acc.add_cyl(p_bot, p_top, 0.056, 0.052, 16, MAT_ALUMINUM, p_up, ao=0.82, mud=0.55)
        acc.add_box(0.5 * (p_bot + p_top), (0.118, 0.072, 0.165), MAT_ALUMINUM, p_up, bevel=0.012, ao=0.80, mud=0.58)
        acc.add_cyl(lca_b, uca_b, 0.022, 0.020, 12, MAT_DARK_STEEL, p_up, ao=0.76, mud=0.55)
        acc.add_cyl(lca_b, tie_o, 0.016, 0.014, 10, MAT_DARK_STEEL, p_up, ao=0.76, mud=0.60)
        # Spindle neck connecting portal output to wheel hub
        acc.add_cyl(p_bot, hub - Vector((0, side * 0.055, 0)), 0.036, 0.036, 14, MAT_DARK_STEEL, p_up, ao=0.76, mud=0.60)
        acc.add_box(hub + Vector((-0.092, -side * 0.068, 0.045)), (0.072, 0.064, 0.100), MAT_DARK_STEEL, p_up, bevel=0.006, ao=0.74, mud=0.50)

        # 4. Chunky 255/70R15 Wheel + Olive Steelie + Brake Rotor
        build_wheel_at_hub(acc, hub, p_whl, float(side), R_tire=R_tire, include_rotor=True)

        # 5. Tie-Rod + Heim/Ball-Joint Ends
        acc.add_cyl(r_in, tie_o, 0.012, 0.012, 10, MAT_CHROME, p_tie, ao=0.84, mud=0.55)
        acc.add_cyl(tie_o - Vector((0, 0, 0.020)), tie_o + Vector((0, 0, 0.020)), 0.019, 0.019, 10, MAT_DARK_STEEL, p_tie, ao=0.74, mud=0.60)

        # 6. Plunging CV Halfshaft + Corrugated Inner/Outer Black Rubber CV Boots!
        acc.add_cyl(cv_in, cv_o, 0.017, 0.017, 10, MAT_DARK_STEEL, p_cv, ao=0.74, mud=0.62)
        acc.add_cyl(cv_in, cv_in.lerp(cv_o, 0.28), 0.044, 0.024, 14, MAT_RUBBER, p_cv, ao=0.65, mud=0.72)
        acc.add_cyl(cv_o, cv_o.lerp(cv_in, 0.28), 0.044, 0.024, 14, MAT_RUBBER, p_cv, ao=0.65, mud=0.72)

        # 7. Monotube Damper Body (upper 58%, thick 54mm body + threaded upper spring collar!)
        acc.add_cyl(sh_hi, sh_hi.lerp(sh_lo, 0.58), 0.027, 0.027, 14, MAT_DARK_STEEL, p_sbar, ao=0.76, mud=0.45)
        acc.add_cyl(sh_hi.lerp(sh_lo, 0.05), sh_hi.lerp(sh_lo, 0.13), 0.050, 0.048, 16, MAT_ALUMINUM, p_sbar, ao=0.86, mud=0.35)

        # 8. Chrome Piston Rod + Seated Lower Spring Perch Cup (bolted directly to sh_lo!)
        acc.add_cyl(sh_lo, sh_lo.lerp(sh_hi, 0.65), 0.012, 0.012, 12, MAT_CHROME, p_spis, ao=0.92, mud=0.20)
        acc.add_cyl(sh_lo.lerp(sh_hi, 0.04), sh_lo.lerp(sh_hi, 0.10), 0.050, 0.046, 16, MAT_ALUMINUM, p_spis, ao=0.86, mud=0.55)

        # 9. Constant-Wire Helical Coil Spring (weathered dark charcoal steel matching Midjourney ref!)
        acc.add_helical_coil(sh_hi, sh_lo, 0.044, 0.0088, 7.0, MAT_COIL, p_coil, ao=0.78, mud=0.45)

    # --- REAR RIGID PORTAL LIVE AXLE + 3-LINK + PANHARD + COILOVERS ---
    ctr, hubL, hubR = Vector(hp_r["axle_ctr"]), Vector(hp_r["hub_L"]), Vector(hp_r["hub_R"])
    ll_cL, ll_aL = Vector(hp_r["ll_ch_L"]), Vector(hp_r["ll_ax_L"])
    ll_cR, ll_aR = Vector(hp_r["ll_ch_R"]), Vector(hp_r["ll_ax_R"])
    ul_c, ul_a   = Vector(hp_r["ul_ch"]), Vector(hp_r["ul_ax"])
    pan_c, pan_a = Vector(hp_r["pan_ch"]), Vector(hp_r["pan_ax"])
    sh_loL, sh_hiL = Vector(hp_r["shock_lo_L"]), Vector(hp_r["shock_hi_L"])
    sh_loR, sh_hiR = Vector(hp_r["shock_lo_R"]), Vector(hp_r["shock_hi_R"])

    # Part 19: Rigid Rear Axle Tube + Tapered Ribbed Diff Pumpkin + Rear Pinion Neck + Left/Right 95mm Portal Drop Boxes!
    acc.add_cyl(Vector((ctr.x, hubR.y + 0.11, ctr.z)), Vector((ctr.x, hubL.y - 0.11, ctr.z)),
                0.044, 0.044, 18, MAT_DARK_STEEL, P_REAR_AXLE, ao=0.72, mud=0.78)
    # Tapered cast differential pumpkin w/ bolted rear inspection cover flange (iconic in Back & Bottom views!)
    acc.add_lathe_axis(ctr, (1, 0, 0),
                       [(0.001, -0.14), (0.095, -0.13), (0.128, -0.06), (0.132, 0.0), (0.118, +0.07), (0.062, +0.13), (0.054, +0.17)],
                       20, MAT_DARK_STEEL, P_REAR_AXLE, ao=0.72, mud=0.82)
    acc.add_cyl(ctr - Vector((0.125, 0, 0)), ctr - Vector((0.145, 0, 0)), 0.098, 0.092, 16, MAT_ALUMINUM, P_REAR_AXLE, ao=0.78, mud=0.72)
    for side, hb in [(+1, hubL), (-1, hubR)]:
        p_t = Vector((hb.x, hb.y - side * 0.112, ctr.z))
        p_b = Vector((hb.x, hb.y - side * 0.112, hb.z))
        acc.add_box(0.5 * (p_t + p_b), (0.120, 0.075, 0.170), MAT_ALUMINUM, P_REAR_AXLE, bevel=0.012, ao=0.78, mud=0.72)
        acc.add_cyl(p_b, hb - Vector((0, side * 0.055, 0)), 0.036, 0.036, 14, MAT_DARK_STEEL, P_REAR_AXLE, ao=0.74, mud=0.72)

    # Parts 20, 21: Rear Left & Rear Right Chunky 255/70R15 Wheels
    build_wheel_at_hub(acc, hubL, P_RL_WHEEL, +1.0, R_tire=R_tire, include_rotor=False)
    build_wheel_at_hub(acc, hubR, P_RR_WHEEL, -1.0, R_tire=R_tire, include_rotor=False)

    # Parts 22..26: Rear Trailing Links, Upper Torque Link, Panhard Rod & Driveshaft + Welded Frame/Axle Brackets!
    for lc, la in [(ll_cL, ll_aL), (ll_cR, ll_aR)]:
        sy_r = 1.0 if lc.y > 0 else -1.0
        # Chassis frame outrigger bracket connecting ladder rail (y=sy*0.30, z=0.44) out to trailing link pivot
        acc.add_box((lc.x, sy_r * 0.365, 0.5 * (lc.z + 0.44)), (0.068, 0.165, abs(0.44 - lc.z) + 0.048),
                    MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.62, mud=0.78)
        # Axle-side welded lower link clevis hanging cleanly from axle tube (z=ctr.z)
        acc.add_box((la.x, la.y, 0.5 * (la.z + ctr.z)), (0.064, 0.058, abs(ctr.z - la.z) + 0.042),
                    MAT_DARK_STEEL, P_REAR_AXLE, bevel=0.003, ao=0.64, mud=0.78)
    # Upper link & Panhard chassis/axle clevis brackets
    acc.add_box((ul_c.x, ul_c.y, 0.5 * (ul_c.z + 0.46)), (0.066, 0.064, abs(ul_c.z - 0.46) + 0.04),
                MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.62, mud=0.74)
    acc.add_box((ul_a.x, ul_a.y, 0.5 * (ul_a.z + ctr.z)), (0.064, 0.062, abs(ul_a.z - ctr.z) + 0.04),
                MAT_DARK_STEEL, P_REAR_AXLE, bevel=0.003, ao=0.64, mud=0.76)
    acc.add_box((pan_c.x, 0.5 * (pan_c.y - 0.30), pan_c.z), (0.062, abs(pan_c.y + 0.30) + 0.065, 0.068),
                MAT_DARK_STEEL, P_CHASSIS, bevel=0.003, ao=0.62, mud=0.76)
    acc.add_box((pan_a.x, pan_a.y, 0.5 * (pan_a.z + ctr.z)), (0.062, 0.056, abs(ctr.z - pan_a.z) + 0.048),
                MAT_DARK_STEEL, P_REAR_AXLE, bevel=0.003, ao=0.64, mud=0.78)
    acc.add_cyl(ll_cL, ll_aL, 0.020, 0.020, 12, MAT_DARK_STEEL, P_RL_LINK, ao=0.74, mud=0.78)
    acc.add_cyl(ll_cR, ll_aR, 0.020, 0.020, 12, MAT_DARK_STEEL, P_RR_LINK, ao=0.74, mud=0.78)
    acc.add_cyl(ul_c, ul_a, 0.018, 0.018, 10, MAT_DARK_STEEL, P_R_UPPER, ao=0.74, mud=0.70)
    acc.add_cyl(pan_c, pan_a, 0.017, 0.017, 10, MAT_ALUMINUM, P_R_PANHARD, ao=0.82, mud=0.72)
    tcase = Vector((0.02, 0.0, 0.41))
    pin_ax = ctr + Vector((0.15, 0.0, 0.0))
    acc.add_cyl(tcase, pin_ax, 0.028, 0.028, 14, MAT_DARK_STEEL, P_R_DSHAFT, ao=0.72, mud=0.75)

    # Parts 27..32: Rear Left & Right Telescoping Coilovers + Welded Upper Shock Towers & Lower Axle Perches!
    for b_id, s_hi, s_lo in [(P_RL_SHK_BAR, sh_hiL, sh_loL), (P_RR_SHK_BAR, sh_hiR, sh_loR)]:
        sy_s = 1.0 if s_hi.y > 0 else -1.0
        # Upper rear shock tower gusseted out from rear ladder rail (y=sy*0.30, z=0.46) up to s_hi (z=0.845)
        acc.add_box((s_hi.x, sy_s * 0.365, 0.5 * (0.46 + s_hi.z)), (0.105, 0.165, (s_hi.z - 0.46) + 0.025),
                    MAT_DARK_STEEL, P_CHASSIS, bevel=0.005, ao=0.64, mud=0.62)
        acc.add_cyl(s_hi - Vector((0, 0, 0.015)), s_hi + Vector((0, 0, 0.022)), 0.052, 0.048, 14, MAT_ALUMINUM, P_CHASSIS, ao=0.84, mud=0.45)
        # Welded lower shock clevis on rear axle tube cradling s_lo
        acc.add_box(s_lo - Vector((0, 0, 0.012)), (0.058, 0.056, 0.048), MAT_DARK_STEEL, P_REAR_AXLE, bevel=0.004, ao=0.70, mud=0.76)
        acc.add_cyl(s_hi, s_hi.lerp(s_lo, 0.58), 0.027, 0.027, 14, MAT_DARK_STEEL, b_id, ao=0.76, mud=0.58)
        acc.add_cyl(s_lo, s_lo.lerp(s_hi, 0.65), 0.012, 0.012, 12, MAT_CHROME, b_id + 1, ao=0.90, mud=0.25)
        acc.add_helical_coil(s_hi, s_lo, 0.046, 0.0092, 7.0, MAT_COIL, b_id + 2, ao=0.78, mud=0.48)


def write_hmesh(path: Path, acc: MeshAcc):
    nv = len(acc.verts)
    nt = len(acc.tris)
    v_arr = np.array(acc.verts, dtype="<f4")
    i_arr = np.array(acc.tris, dtype="<u4")
    hdr = struct.pack("<8sII", b"HMESH001", nv, nt)
    path.write_bytes(hdr + v_arr.tobytes() + i_arr.tobytes())
    print(f"Exported {path.name}: {nv:,} verts, {nt:,} tris ({path.stat().st_size / 1024:.1f} KB)")


def save_blend_file(acc: MeshAcc, glass: MeshAcc):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name, a in [("Jeep_2046_3a6467c2_BodyAndSusp", acc), ("Jeep_2046_3a6467c2_Glass", glass)]:
        pts = [(v[0], v[1], v[2]) for v in a.verts]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(pts, [], a.tris)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
    out_b = BLEND_DIR / "scene03_jeep_3a6467c2.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_b))
    print(f"Saved Blender 5.2 project -> {out_b}")


def main():
    kin = json.loads(KIN_PATH.read_text())
    acc = MeshAcc()
    glass = MeshAcc()
    build_body_shell(acc, glass)
    build_suspension(acc, kin)

    write_hmesh(HERO_DIR / "scene03_jeep.hmesh", acc)
    write_hmesh(HERO_DIR / "scene03_jeep_glass.hmesh", glass)

    rig_meta = {
        "version": 4,
        "vehicle": "2046 Highland Micro-Jeep (Car A 3a6467c2 — Pass 4 Religious AnyMachine Match)",
        "bind_space": "chassis_local_neutral",
        "part_count": 35,
        "wiper_pivot": [0.29, -0.22, 1.55],
        "steering_wheel": {"center": [0.17, -0.32, 1.17], "axis": [-0.882, 0.0, 0.471], "radius": 0.16},
        "driver_seat": {"cushion_top": [-0.12, -0.32, 0.775], "backrest_front_x": -0.245, "side_y": -0.32},
        "headlamps": [[1.39, +0.535, 0.797], [1.39, -0.535, 0.797]],
        "taillamps": [[-1.36, +0.57, 0.70], [-1.36, -0.57, 0.70]],
        "dimensions_m": {"length": 2.74, "width": 1.56, "height": 1.64, "wheelbase": 1.86, "track": 1.42},
        "com_local_m": [0.04, 0.0, 0.72],
        "mass_sprung_kg": 960.0,
        "mass_unsprung_corner_kg": 36.0,
        "inertia_diag": [290.0, 880.0, 940.0],
    }
    (HERO_DIR / "scene03_jeep_rig.json").write_text(json.dumps(rig_meta, indent=2))
    save_blend_file(acc, glass)


if __name__ == "__main__":
    main()
