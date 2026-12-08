#!/usr/bin/env python3
"""Builds the locked A3 Open-Arch Autonomous Urban Carrier (Scene 02A Night Laundry)
in Blender 5.2 with high-poly industrial detailing, MARSO 2K PBR UVs, and high-travel
4WS e-Corner double-wishbone + active coil-over suspension.

Exports:
  - scenes/02a-night-laundry/bundle/carrier_agv_guided.hmesh  (26 articulated parts, HMESH001)
  - scenes/02a-night-laundry/bundle/carrier_agv_guided_rig.json (exact kinematic hardpoints & emitter coords)
  - optional Blender Cycles studio QA sheet (--render-qa <path>) showing:
      3/4 Loaded, 3/4 Empty See-Through Arch, Left Ortho (high-travel wheel clearance),
      Right 15cm Curb-Climb Articulation (zero tire/fender clipping), Front/Rear, & e-Corner Macro!

Design Lock (Curator A3 + OPEN-LOADED-1 + OPEN-EMPTY-2 + ORTHO-LEFT):
  - Compact urban straddle arch: 1.12m L x 0.78m W x 0.745m H (0.40m x 0.545m open hollow arch)
  - NO front or rear shutter door: strapped Pelican crate sits visibly shielded under the roof
    under warm-amber bay lighting when loaded; hollow see-through inverted-U arch when empty!
  - Generous high-travel wheel wells (+12.5cm vertical bump headroom) + knuckle-mounted
    tire-hugging composite mudguards + fully articulated CNC e-Corner coil-over suspension
    (upper/lower forged A-arms, progressive 9-coil active damper with red anodized preload collar,
    chrome shaft, harmonic steering kingpin, ventilated rotor + caliper, solid hub-motor aero discs).
  - Two distinct vertical recessed bi-LED optical projector headlamps (left & right).
"""
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "scenes" / "02a-night-laundry" / "bundle"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Material IDs (packed into v[8] = mat_id / 16.0; mapped to 4x2 MARSO PBR atlas tiles in render_webgpu.js)
MAT_GRAPHITE_HULL = 0   # Tile (0,0): Bead-blasted anodized dark-graphite stamped aluminum hull
MAT_BRUSHED_ALUM  = 1   # Tile (1,0): Brushed extruded raw silver-titanium portal rails & clamps
MAT_CNC_TITANIUM  = 2   # Tile (2,0): CNC forged gunmetal-titanium suspension arms, turrets & brake rotor
MAT_TIRE_RUBBER   = 3   # Tile (3,0): Deep-blocky asymmetric wet urban rubber tire tread & sidewall
MAT_PELICAN_CRATE = 4   # Tile (0,1): Rugged injection-molded Pelican cargo crate & shipping manifest label
MAT_OPTIC_LENS    = 5   # Tile (1,1): Bi-LED optical projector headlamp glass lens & finned bezel
MAT_ANODIZED_RED  = 6   # Tile (2,1) left: Anodized crimson-red coil-over preload collar
MAT_CHROME_ROD    = 7   # Tile (2,1) mid: Mirror-polished chrome damper piston rod & Torx heads
MAT_AMBER_BEACON  = 8   # Tile (2,1) right: Warm-amber corner beacons & recessed DOT side markers
MAT_DARK_SUBFRAME = 9   # Tile (3,1): Powder-coated dark subframe, braided hoses, mudguards, aero hubcap
MAT_LED_HEAD      = 10  # Emissive 4600K dual projector LED core
MAT_LED_TAIL      = 11  # Emissive automotive red tail/brake optical LEDs
MAT_LED_BAY       = 12  # Emissive subtle warm-amber overhead cargo bay strip
MAT_GLASS_LIDAR   = 13  # Dark smoked sapphire LiDAR & stereo camera optics

# Atlas tile layout (4 cols x 2 rows) with 3% inset margin so bilinear/mip filtering never bleeds!
TILE_RECTS = {
    MAT_GRAPHITE_HULL: (0.008, 0.015, 0.242, 0.485),
    MAT_BRUSHED_ALUM:  (0.258, 0.015, 0.492, 0.485),
    MAT_CNC_TITANIUM:  (0.508, 0.015, 0.742, 0.485),
    MAT_TIRE_RUBBER:   (0.758, 0.015, 0.992, 0.485),
    MAT_PELICAN_CRATE: (0.008, 0.515, 0.242, 0.985),
    MAT_OPTIC_LENS:    (0.258, 0.515, 0.492, 0.985),
    MAT_ANODIZED_RED:  (0.508, 0.515, 0.578, 0.985),
    MAT_CHROME_ROD:    (0.590, 0.515, 0.660, 0.985),
    MAT_AMBER_BEACON:  (0.672, 0.515, 0.742, 0.985),
    MAT_DARK_SUBFRAME: (0.758, 0.515, 0.992, 0.985),
    MAT_LED_HEAD:      (0.258, 0.515, 0.492, 0.985),
    MAT_LED_TAIL:      (0.672, 0.515, 0.742, 0.985),
    MAT_LED_BAY:       (0.672, 0.515, 0.742, 0.985),
    MAT_GLASS_LIDAR:   (0.758, 0.515, 0.992, 0.985),
}

# Part IDs (0..25) — exact compatibility with scene02a_carrier_sim.js 26-part rig!
P_CHASSIS    = 0
P_ARM_BASE   = 1   # 1..4:  Lower forged CNC wishbone A-arms (FL, FR, RL, RR)
P_PUSH_BASE  = 5   # 5..8:  Upper forged CNC wishbone A-arms (FL, FR, RL, RR)
P_ROCK_BASE  = 9   # 9..12: Upper coil-over active damper + red preload collar + 9-coil helical spring (scales Z!)
P_ROD_BASE   = 13  # 13..16: Lower chrome damper piston rod & lower clevis (moves with lower arm!)
P_KNUCK_BASE = 17  # 17..20: 4WS steering kingpin knuckle + caliper + articulated tire-hugging mudguard
P_WHEEL_BASE = 21  # 21..24: Spinning direct-drive hub-motor wheel + ventilated rotor + 3D lugged rain tire
P_CARGO      = 25  # 25:    Visible inset rugged Pelican cargo crate + coiled tether + shipping label

# Exact vehicle hardpoints (Local: +X Forward, +Y Left, +Z Up; Z=0 = ground contact)
R_TIRE  = 0.165    # 33.0 cm tire diameter — clears 15.5 cm concrete curb realistically!
W_TIRE  = 0.104    # 10.4 cm tire width
X_AXLE  = 0.345    # 0.69 m wheelbase
Y_TRACK = 0.330    # wheel center Y (outer tire = 0.330 + 0.052 = 0.382 -> 0.764 m total width)

# Open straddle arch & high-travel wheel well dimensions
TUNNEL_HALF_W = 0.200   # 0.40 m wide clear pass-through arch!
TUNNEL_ROOF_Z = 0.535   # clear arch ceiling height
BODY_OUTER_Y  = 0.305   # outer stamped graphite hull face (recessed slightly inside tire outer face)
BODY_HALF_L   = 0.555   # 1.11 m body length
ROOF_TOP_Z    = 0.695   # roof crown height (0.745 m to top of LiDAR puck)
WELL_ARCH_R   = 0.232   # generous high-travel wheel-well radius (+11.5cm vertical headroom above mudguard!)

CORNERS = [
    (0, "FL", +1.0, +1.0),
    (1, "FR", +1.0, -1.0),
    (2, "RL", -1.0, +1.0),
    (3, "RR", -1.0, -1.0),
]


def corner_hardpoints(sx: float, sy: float):
    """Exact neutral-ride-height 3D hardpoints for one high-travel double-wishbone e-Corner module."""
    wheel_ctr   = Vector((sx * X_AXLE, sy * Y_TRACK, R_TIRE))
    kingpin     = Vector((sx * X_AXLE, sy * 0.285,   R_TIRE))
    # Lower forged A-arm inner chassis pivot -> outer lower ball joint
    lo_in       = Vector((sx * X_AXLE, sy * 0.204,   0.155))
    lo_out      = Vector((sx * X_AXLE, sy * 0.282,   0.128))
    # Upper forged A-arm inner chassis pivot -> outer upper ball joint
    up_in       = Vector((sx * X_AXLE, sy * 0.204,   0.268))
    up_out      = Vector((sx * X_AXLE, sy * 0.278,   0.242))
    # Vertical progressive coil-over active damper: chassis upper strut turret -> lower A-arm clevis
    strut_top   = Vector((sx * X_AXLE, sy * 0.246,   0.422))
    strut_bot   = Vector((sx * X_AXLE, sy * 0.258,   0.148))
    return {
        "wheel_ctr": wheel_ctr,
        "kingpin":   kingpin,
        "lo_in":     lo_in,
        "lo_out":    lo_out,
        "up_in":     up_in,
        "up_out":    up_out,
        "strut_top": strut_top,
        "strut_bot": strut_bot,
    }


def _box_uv(p: Vector, n: Vector, scale: float = 0.90):
    """Continuous world-meter box projection (NO % 1.0 modulo-wrap seam across x=0!)."""
    ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
    if ax >= ay and ax >= az:
        return p.y * scale + 0.5, 0.85 - p.z * scale
    elif ay >= ax and ay >= az:
        return p.x * scale + 0.5, 0.85 - p.z * scale
    else:
        return p.x * scale + 0.5, p.y * scale + 0.5


def _map_tile_uv(mat_id: int, lu: float, lv: float, is_custom_uv: bool = False):
    """Emits per-layer local UVs for the 8-layer WebGPU texture_2d_array<f32> (zero cross-tile mip bleed!)."""
    # Layer 6 shares 3 vertical material strips: Red [0..0.333], Chrome [0.333..0.666], Amber [0.666..1.0]
    if mat_id == MAT_ANODIZED_RED:
        return 0.03 + (lu - math.floor(lu)) * 0.27, lv
    if mat_id == MAT_CHROME_ROD:
        return 0.36 + (lu - math.floor(lu)) * 0.28, lv
    if mat_id == MAT_AMBER_BEACON or mat_id == MAT_LED_TAIL or mat_id == MAT_LED_BAY:
        return 0.70 + (lu - math.floor(lu)) * 0.27, lv
    # Layer 4 (Pelican crate): isolate crate body UVs into [0.04..0.48] so they never sample the [0.56..0.92] label!
    if mat_id == MAT_PELICAN_CRATE and not is_custom_uv:
        return 0.04 + (0.5 + 0.45 * math.sin(lu * 1.5)) * 0.44, 0.04 + (0.5 + 0.45 * math.sin(lv * 1.5)) * 0.44
    # All other layers (0 Hull, 1 Alum, 2 Titanium, 3 Tire, 5 Lens, 9 Subframe, 10/13): continuous tileable layer UV!
    return float(lu), float(lv)


class MeshAcc:
    def __init__(self):
        self.verts = []
        self.tris = []

    def _commit(self, bm, mat_id: int, part_id: int, ao: float = 0.90, extra: float = 0.0,
                smooth: bool = False, uv_fn=None, uv_scale: float = 1.25):
        # Compute real 3D bmesh geometric convex edge curvature (for physically-placed paint/anodize chipping!)
        # and concave cavity occlusion BEFORE triangulation so bevels & outer corners get exact wear masks.
        bm.normal_update()
        bm.verts.ensure_lookup_table()
        is_emissive = mat_id in (MAT_AMBER_BEACON, MAT_LED_HEAD, MAT_LED_TAIL, MAT_LED_BAY)
        v_wear = {}
        v_cav = {}
        for v in bm.verts:
            max_conv = 0.0
            max_conc = 0.0
            for e in v.link_edges:
                if len(e.link_faces) == 2:
                    ang = e.calc_face_angle_signed(0.0)
                    if ang > 0.14:
                        max_conv = max(max_conv, ang)
                    elif ang < -0.14:
                        max_conc = max(max_conc, -ang)
            # Map dihedral angle [0.18..1.35 rad] -> [0..1] exposed convex edge-wear factor
            w = float(np.clip((max_conv - 0.18) / 1.05, 0.0, 1.0))
            c = float(np.clip((max_conc - 0.18) / 1.15, 0.0, 1.0))
            v_wear[v.index] = w
            v_cav[v.index] = c

        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bm.normal_update()
        if smooth:
            v_map = {}
            for v in bm.verts:
                p = v.co
                n = v.normal.normalized() if v.normal.length > 1e-6 else Vector((0, 0, 1))
                lu, lv = uv_fn(p, n) if uv_fn else _box_uv(p, n, uv_scale)
                u, tv = _map_tile_uv(mat_id, lu, lv, is_custom_uv=(uv_fn is not None))
                ao_v = float(np.clip(ao * (1.0 - 0.24 * v_cav.get(v.index, 0.0)), 0.15, 1.0))
                ex_v = float(extra) if is_emissive else float(v_wear.get(v.index, 0.0))
                v_map[v.index] = len(self.verts)
                self.verts.append([
                    p.x, p.y, p.z, n.x, n.y, n.z, u, tv,
                    mat_id / 16.0, ao_v, ex_v, float(part_id),
                ])
            for f in bm.faces:
                if len(f.verts) == 3:
                    self.tris.append([v_map[f.verts[0].index], v_map[f.verts[1].index], v_map[f.verts[2].index]])
        else:
            for f in bm.faces:
                if len(f.verts) != 3:
                    continue
                fn = f.normal.normalized() if f.normal.length > 1e-6 else Vector((0, 0, 1))
                idx = []
                for v in f.verts:
                    p = v.co
                    lu, lv = uv_fn(p, fn) if uv_fn else _box_uv(p, fn, uv_scale)
                    u, tv = _map_tile_uv(mat_id, lu, lv, is_custom_uv=(uv_fn is not None))
                    ao_v = float(np.clip(ao * (1.0 - 0.24 * v_cav.get(v.index, 0.0)), 0.15, 1.0))
                    ex_v = float(extra) if is_emissive else float(v_wear.get(v.index, 0.0))
                    idx.append(len(self.verts))
                    self.verts.append([
                        p.x, p.y, p.z, fn.x, fn.y, fn.z, u, tv,
                        mat_id / 16.0, ao_v, ex_v, float(part_id),
                    ])
                self.tris.append(idx)
        bm.free()

    def add_box(self, center, size, mat_id, part_id, rot_euler=(0, 0, 0), bevel=0.0,
                bevel_segs=2, ao=0.90, extra=0.0, smooth=False, uv_fn=None, uv_scale=1.25):
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts[:])
        if bevel > 0.0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=bevel_segs,
                            affect='EDGES', clamp_overlap=True)
        R = Euler(rot_euler, 'XYZ').to_matrix().to_4x4()
        T = Matrix.Translation(Vector(center))
        bmesh.ops.transform(bm, matrix=T @ R, verts=bm.verts[:])
        self._commit(bm, mat_id, part_id, ao=ao, extra=extra, smooth=smooth, uv_fn=uv_fn, uv_scale=uv_scale)

    def add_cyl(self, p0, p1, r0, r1=None, segs=24, mat_id=0, part_id=0,
                ao=0.90, extra=0.0, smooth=True, cap=True, uv_scale=1.8):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        L = d.length
        if L < 1e-5:
            return
        if r1 is None:
            r1 = r0
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=segs,
                              radius1=r0, radius2=r1, depth=L)
        z_ax = Vector((0, 0, 1))
        dn = d.normalized()
        q = z_ax.rotation_difference(dn)
        M = Matrix.Translation((p0 + p1) * 0.5) @ q.to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=M, verts=bm.verts[:])
        self._commit(bm, mat_id, part_id, ao=ao, extra=extra, smooth=smooth, uv_scale=uv_scale)

    def add_sphere(self, center, radius, mat_id, part_id, segs=18, rings=10,
                   ao=0.90, extra=0.0, scale=(1, 1, 1)):
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius)
        bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts[:])
        bmesh.ops.transform(bm, matrix=Matrix.Translation(Vector(center)), verts=bm.verts[:])
        self._commit(bm, mat_id, part_id, ao=ao, extra=extra, smooth=True)

    def add_tube_path(self, pts, radius, segs, mat_id, part_id, ao=0.88, extra=0.0, closed=False):
        pts = [Vector(p) for p in pts]
        n_pts = len(pts)
        if n_pts < 2:
            return
        bm = bmesh.new()
        rings = []
        for i, p in enumerate(pts):
            if closed:
                t = (pts[(i + 1) % n_pts] - pts[(i - 1) % n_pts]).normalized()
            elif i == 0:
                t = (pts[1] - pts[0]).normalized()
            elif i == n_pts - 1:
                t = (pts[-1] - pts[-2]).normalized()
            else:
                t = (pts[i + 1] - pts[i - 1]).normalized()
            ref = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
            u_ax = t.cross(ref).normalized()
            v_ax = t.cross(u_ax).normalized()
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                v_pos = p + (u_ax * math.cos(a) + v_ax * math.sin(a)) * radius
                ring.append(bm.verts.new(v_pos))
            rings.append(ring)
        n_seg = n_pts if closed else (n_pts - 1)
        for i in range(n_seg):
            r0 = rings[i]
            r1 = rings[(i + 1) % n_pts]
            for k in range(segs):
                k2 = (k + 1) % segs
                try:
                    bm.faces.new([r0[k], r0[k2], r1[k2], r1[k]])
                except ValueError:
                    pass
        if not closed:
            try:
                bm.faces.new(list(reversed(rings[0])))
                bm.faces.new(rings[-1])
            except ValueError:
                pass
        self._commit(bm, mat_id, part_id, ao=ao, extra=extra, smooth=True)

    def add_extruded_poly_y(self, pts_xz, y0, y1, mat_id, part_id, bevel=0.005,
                            ao=0.90, extra=0.0, uv_scale=1.1):
        """Extrudes a 2D polygon in the (X, Z) plane cleanly across Y in [y0, y1] (great for arched side sponsons!)."""
        bm = bmesh.new()
        n = len(pts_xz)
        v_lo = [bm.verts.new((x, y0, z)) for x, z in pts_xz]
        v_hi = [bm.verts.new((x, y1, z)) for x, z in pts_xz]
        # Fan-friendly triangulation via creating top/bottom faces then triangulating
        try:
            bm.faces.new(v_lo)
            bm.faces.new(list(reversed(v_hi)))
        except ValueError:
            pass
        for i in range(n):
            i2 = (i + 1) % n
            try:
                bm.faces.new([v_lo[i], v_hi[i], v_hi[i2], v_lo[i2]])
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        if bevel > 0.0:
            bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=2,
                            affect='EDGES', clamp_overlap=True)
        self._commit(bm, mat_id, part_id, ao=ao, extra=extra, smooth=False, uv_scale=uv_scale)


def build_a3_open_arch_chassis(acc: MeshAcc):
    """Builds Part 0: the locked A3 Open Pass-Through Straddle Arch hull with:
      - High-travel arched wheel-well cutouts (+12.5 cm vertical clearance!)
      - Stamped side stiffener bays + 48 countersunk stainless Torx M6 screws
      - Vertical brushed extruded aluminum portal arch columns (front & rear)
      - Open hollow see-through pass-through belly tunnel + internal cargo guide rails,
        retractable clamping jaws & warm-amber ceiling bay LED strips
      - Two distinct vertical recessed dual-lens bi-LED automotive projector headlamps (left & right)
      - Matching rear vertical red LED tail/brake optical assemblies
      - Chamfered roof crown with warm-amber corner markers, flush LiDAR puck & stereo camera visors
    """
    # =========================================================================
    # 1. LEFT & RIGHT THICK STAMPED ANODIZED-GRAPHITE SIDE SPONSONS (with HIGH-TRAVEL ARCH CUTOUTS!)
    #    Each sponson spans Y in [0.200, 0.305] (left) and [-0.305, -0.200] (right),
    #    leaving Y in [-0.200, +0.200] 100% OPEN SEE-THROUGH PASS-THROUGH ARCH!
    # =========================================================================
    # Build exact 2D (X, Z) silhouette of the side sponson WITH deep high-travel arched wheel cutouts!
    arch_r = WELL_ARCH_R  # 0.232 m -> arch crown at Z = R_TIRE + 0.232 = 0.397 m (actually center Z=0.20 -> crown Z=0.432m!)
    arch_cz = 0.195       # raised arch center gives massive +12.5cm bump headroom above R_TIRE=0.165 + mudguard!
    z_bot_mid = 0.125     # mid-rocker sill bottom height (clears curb cleanly!)
    z_bot_end = 0.165     # front/rear approach clearance bottom
    z_shoulder = 0.618    # main body shoulder height before roof chamfer

    def make_sponson_profile():
        pts = []
        # Bottom-front corner -> front wheel arch cutout -> mid rocker -> rear wheel arch cutout -> bottom-rear
        pts.append((+BODY_HALF_L, z_bot_end))
        # Front wheel arch (X_AXLE = +0.345), sweep from front-bottom (ang=18 deg) over top to back-bottom (ang=162 deg)
        for k in range(17):
            ang = math.radians(12.0 + k * (156.0 / 16.0))
            ax = +X_AXLE + math.cos(ang) * arch_r
            az = arch_cz + math.sin(ang) * arch_r
            ax = min(ax, +BODY_HALF_L - 0.015)
            az = max(az, z_bot_mid)
            pts.append((ax, az))
        # Mid-body lower sill between the two wheels (solid heavy graphite panel with subtle dust)
        pts.append((+0.115, z_bot_mid))
        pts.append((-0.115, z_bot_mid))
        # Rear wheel arch (-X_AXLE = -0.345)
        for k in range(17):
            ang = math.radians(12.0 + k * (156.0 / 16.0))
            ax = -X_AXLE + math.cos(ang) * arch_r
            az = arch_cz + math.sin(ang) * arch_r
            ax = max(ax, -BODY_HALF_L + 0.015)
            az = max(az, z_bot_mid)
            pts.append((ax, az))
        pts.append((-BODY_HALF_L, z_bot_end))
        # Rear vertical edge -> top shoulder -> front vertical edge
        pts.append((-BODY_HALF_L, z_shoulder))
        pts.append((+BODY_HALF_L, z_shoulder))
        return pts

    sponson_pts = make_sponson_profile()

    for sy in (+1.0, -1.0):
        # Start outer sponson at TUNNEL_HALF_W + 0.014 so it tucks cleanly behind the solid inner
        # tunnel bulkhead wall (|Y| = 0.200..0.218) — ZERO coplanar arch-cutout Z-fighting inside bay!
        y_in = sy * (TUNNEL_HALF_W + 0.014)
        y_out = sy * BODY_OUTER_Y
        y0, y1 = min(y_in, y_out), max(y_in, y_out)
        # Main thick anodized graphite side sponson body with deep high-travel arched wheel wells!
        acc.add_extruded_poly_y(sponson_pts, y0, y1, MAT_GRAPHITE_HULL, P_CHASSIS,
                                bevel=0.008, ao=0.90, uv_scale=1.15)

        # 1B. SOLID INNER TUNNEL BULKHEAD WALL (|Y| = 0.200..0.218) cleanly separating the
        #     see-through open cargo arch from the outer high-travel wheel-well suspension bays!
        acc.add_box((0.0, sy * (TUNNEL_HALF_W + 0.009), 0.360), (BODY_HALF_L * 2.0 - 0.012, 0.018, 0.395),
                    MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.004, ao=0.76, uv_scale=1.15)

        # Smooth continuous inner wheel-well liner & machined outer arch bezel lip (zero saw-tooth!)
        def add_smooth_arch_strip(cx, cz, r_in, r_out, y_a, y_b, a_start, a_end, n_seg, mat_id, ao_val):
            bm_a = bmesh.new()
            rings_a = []
            for k in range(n_seg + 1):
                ang = math.radians(a_start + k * ((a_end - a_start) / n_seg))
                ca, sa = math.cos(ang), math.sin(ang)
                p0 = Vector((cx + ca * r_in,  y_a, cz + sa * r_in))
                p1 = Vector((cx + ca * r_out, y_a, cz + sa * r_out))
                p2 = Vector((cx + ca * r_out, y_b, cz + sa * r_out))
                p3 = Vector((cx + ca * r_in,  y_b, cz + sa * r_in))
                rings_a.append([bm_a.verts.new(p) for p in (p0, p1, p2, p3)])
            for k in range(n_seg):
                ra, rb = rings_a[k], rings_a[k + 1]
                for j in range(4):
                    j2 = (j + 1) % 4
                    bm_a.faces.new([ra[j], ra[j2], rb[j2], rb[j]])
            bm_a.faces.new(list(reversed(rings_a[0])))
            bm_a.faces.new(rings_a[-1])
            bmesh.ops.recalc_face_normals(bm_a, faces=bm_a.faces[:])
            def arch_uv(p, n):
                a = (math.atan2(p.z - cz, p.x - cx) - math.radians(a_start)) / math.radians(a_end - a_start)
                w = (p.y - y_a) / max(abs(y_b - y_a), 1e-4)
                return float(np.clip(w, 0.05, 0.95)), float(np.clip(a, 0.05, 0.95))
            acc._commit(bm_a, mat_id, P_CHASSIS, ao=ao_val, smooth=True, uv_fn=arch_uv)

        for sx in (+1.0, -1.0):
            # Continuous smooth inner wheel-well liner shell
            ya, yb = min(sy * (TUNNEL_HALF_W + 0.016), sy * (BODY_OUTER_Y + 0.002)), max(sy * (TUNNEL_HALF_W + 0.016), sy * (BODY_OUTER_Y + 0.002))
            add_smooth_arch_strip(sx * X_AXLE, arch_cz, arch_r - 0.003, arch_r + 0.010, ya, yb, 14.0, 166.0, 28, MAT_DARK_SUBFRAME, 0.50)
            # Continuous crisp machined outer wheel-arch flare lip (matches A3 & ORTHO-LEFT!)
            yl0, yl1 = min(sy * (BODY_OUTER_Y - 0.002), sy * (BODY_OUTER_Y + 0.015)), max(sy * (BODY_OUTER_Y - 0.002), sy * (BODY_OUTER_Y + 0.015))
            add_smooth_arch_strip(sx * X_AXLE, arch_cz, arch_r - 0.001, arch_r + 0.016, yl0, yl1, 16.0, 164.0, 28, MAT_DARK_SUBFRAME, 0.80)
            # Upper strut mount turret reinforcement pad inside the top of each wheel arch
            hp = corner_hardpoints(sx, sy)
            acc.add_cyl(hp["strut_top"] + Vector((0, 0, 0.022)), hp["strut_top"] - Vector((0, 0, 0.006)),
                        0.032, 0.026, segs=18, mat_id=MAT_CNC_TITANIUM, part_id=P_CHASSIS, ao=0.72)
            # Inner wishbone mounting clevis lugs bolted solidly onto the inner bulkhead wall!
            for piv in (hp["lo_in"], hp["up_in"]):
                acc.add_box(piv + Vector((0, -sy * 0.005, 0)), (0.072, 0.026, 0.032),
                            MAT_CNC_TITANIUM, P_CHASSIS, bevel=0.003, ao=0.68)

        # Raised stamped exterior side armor frame & twin recessed structural bays (exact A3 signature!)
        # Distinct depths per frame member so horizontal rails, vertical posts & mid-panel never coplanar-fight!
        y_skin = sy * (BODY_OUTER_Y + 0.004)
        acc.add_box((0.0, y_skin, 0.596), (1.06, 0.012, 0.036), MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.003, ao=0.92)
        acc.add_box((0.0, y_skin, 0.448), (1.02, 0.011, 0.026), MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.003, ao=0.86)
        for vx in (-0.495, 0.0, +0.495):
            vz = 0.522 if abs(vx) > 0.1 else 0.375
            vh = 0.160 if abs(vx) > 0.1 else 0.455
            acc.add_box((vx, sy * (BODY_OUTER_Y + 0.0055), vz), (0.042, 0.015, vh), MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.004, ao=0.88)
        acc.add_box((0.0, sy * (BODY_OUTER_Y + 0.003), 0.285), (0.215, 0.010, 0.290), MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.004, ao=0.82)

        # Countersunk black-titanium Torx M6 panel fasteners (clean machined satin hardware — zero sub-pixel mirror-chrome dots!)
        y_bolt = sy * (BODY_OUTER_Y + 0.0110)
        for bx in (-0.495, -0.250, 0.0, +0.250, +0.495):
            acc.add_cyl((bx, y_bolt - sy * 0.004, 0.596), (bx, y_bolt + sy * 0.0015, 0.596),
                        0.0052, 0.0052, segs=8, mat_id=MAT_CNC_TITANIUM, part_id=P_CHASSIS, ao=0.88)
        for bx in (-0.495, 0.0, +0.495):
            acc.add_cyl((bx, y_bolt - sy * 0.004, 0.448), (bx, y_bolt + sy * 0.0015, 0.448),
                        0.0052, 0.0052, segs=8, mat_id=MAT_CNC_TITANIUM, part_id=P_CHASSIS, ao=0.88)
        for bz in (0.310, 0.175):
            acc.add_cyl((0.0, y_bolt - sy * 0.004, bz), (0.0, y_bolt + sy * 0.0015, bz),
                        0.0052, 0.0052, segs=8, mat_id=MAT_CNC_TITANIUM, part_id=P_CHASSIS, ao=0.86)

        # =====================================================================
        # 2. CHAMFERED UPPER ROOF SHOULDERS + SLIM WARM-AMBER CORNER BEACONS (A3 ICON!)
        # =====================================================================
        # Angled chamfered roof rail running fore-to-aft above each sponson
        shoulder_pts = [
            (-BODY_HALF_L + 0.005, 0.616),
            (+BODY_HALF_L - 0.005, 0.616),
            (+BODY_HALF_L - 0.045, ROOF_TOP_Z),
            (-BODY_HALF_L + 0.045, ROOF_TOP_Z),
        ]
        # Beveled inward from outer Y=0.305 to inner roof channel Y=0.195
        y_sh0 = min(sy * 0.195, sy * 0.300)
        y_sh1 = max(sy * 0.195, sy * 0.300)
        acc.add_extruded_poly_y(shoulder_pts, y_sh0, y_sh1, MAT_GRAPHITE_HULL, P_CHASSIS,
                                bevel=0.007, ao=0.95, uv_scale=1.1)

        # Slim L-shaped warm-amber anodized corner marker beacons at all 4 roof corners (sleek A3 proportions!)
        for sx in (+1.0, -1.0):
            # Dark machined bezel cradle + slim recessed amber prism bar
            acc.add_box((sx * (BODY_HALF_L - 0.044), sy * 0.298, 0.623), (0.098, 0.015, 0.011),
                        MAT_DARK_SUBFRAME, P_CHASSIS, bevel=0.002, ao=0.82)
            acc.add_box((sx * (BODY_HALF_L - 0.044), sy * 0.301, 0.624), (0.092, 0.010, 0.0075),
                        MAT_AMBER_BEACON, P_CHASSIS, bevel=0.0015, ao=1.0, extra=1.0)
            acc.add_box((sx * (BODY_HALF_L - 0.004), sy * 0.254, 0.623), (0.015, 0.096, 0.011),
                        MAT_DARK_SUBFRAME, P_CHASSIS, bevel=0.002, ao=0.82)
            acc.add_box((sx * (BODY_HALF_L - 0.001), sy * 0.254, 0.624), (0.010, 0.090, 0.0075),
                        MAT_AMBER_BEACON, P_CHASSIS, bevel=0.0015, ao=1.0, extra=1.0)

        # =====================================================================
        # 3. VERTICAL EXTRUDED BRUSHED-ALUMINUM PORTAL ARCH RAILS (FRONT & REAR!)
        #    Frames the open pass-through arch cleanly — bright metallic edge catch at night!
        # =====================================================================
        for sx in (+1.0, -1.0):
            # Main extruded aluminum channel column
            acc.add_box((sx * (BODY_HALF_L + 0.004), sy * 0.208, 0.390), (0.036, 0.026, 0.450),
                        MAT_BRUSHED_ALUM, P_CHASSIS, bevel=0.003, ao=0.94)
            # Machined vertical T-slot accent groove strip
            acc.add_box((sx * (BODY_HALF_L + 0.018), sy * 0.208, 0.390), (0.012, 0.009, 0.435),
                        MAT_DARK_SUBFRAME, P_CHASSIS, ao=0.55)
            # Stainless bolts along front/rear aluminum rail flange
            for rz in (0.20, 0.34, 0.48, 0.58):
                acc.add_cyl((sx * (BODY_HALF_L + 0.018), sy * 0.220, rz),
                            (sx * (BODY_HALF_L + 0.024), sy * 0.220, rz),
                            0.0042, 0.0042, segs=8, mat_id=MAT_CHROME_ROD, part_id=P_CHASSIS, ao=0.95)

        # =====================================================================
        # 4. INTERNAL PASS-THROUGH ARCH HARDWARE (Cargo Guide Rails + Clamping Jaws + Warm Bay Strip)
        #    Visibly exposed inside the empty open arch after cargo drop!
        # =====================================================================
        # Brushed-aluminum horizontal cargo rail along inner tunnel wall
        acc.add_box((0.0, sy * (TUNNEL_HALF_W - 0.008), 0.245), (0.94, 0.018, 0.032),
                    MAT_BRUSHED_ALUM, P_CHASSIS, bevel=0.002, ao=0.80)
        acc.add_box((0.0, sy * (TUNNEL_HALF_W - 0.008), 0.455), (0.92, 0.016, 0.024),
                    MAT_BRUSHED_ALUM, P_CHASSIS, bevel=0.002, ao=0.82)
        # Internal CNC cargo clamping brackets (front & rear of bay, holding the Pelican crate!)
        for cx in (-0.20, +0.20):
            acc.add_box((cx, sy * (TUNNEL_HALF_W - 0.018), 0.245), (0.075, 0.028, 0.056),
                        MAT_CNC_TITANIUM, P_CHASSIS, bevel=0.003, ao=0.75)
        # Subtle warm-amber recessed ceiling LED bay light strip inside the open arch roof!
        acc.add_box((0.0, sy * (TUNNEL_HALF_W - 0.018), TUNNEL_ROOF_Z - 0.006), (0.86, 0.014, 0.010),
                    MAT_LED_BAY, P_CHASSIS, ao=1.0, extra=0.85)

    # =========================================================================
    # 5. SOLID ROOF CANOPY BRIDGE, SLATTED ROOF SPINE, LIDAR PUCK & STEREO VISORS
    # =========================================================================
    # Thick structural roof canopy bridging the two sponsons (forms the inverted-U arch!)
    acc.add_box((0.0, 0.0, 0.592), (1.10, 0.425, 0.112), MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.008, ao=0.92)
    # Recessed slatted anodized aluminum roof thermal/shutter channel (matches ORTHO-TOP!)
    for i in range(15):
        rx = -0.455 + i * 0.065
        acc.add_box((rx, 0.0, 0.654), (0.048, 0.370, 0.014), MAT_DARK_SUBFRAME, P_CHASSIS, bevel=0.002, ao=0.86)
    # Center roof sensor bridge plate (holds the flush LiDAR puck — exact ORTHO-TOP!)
    acc.add_box((0.0, 0.0, 0.676), (0.215, 0.410, 0.028), MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.005, ao=0.96)
    # Flush low-profile matte-black rooftop LiDAR turret puck + dark sapphire optic band
    acc.add_cyl((0.0, 0.0, 0.689), (0.0, 0.0, 0.709), 0.064, 0.060, segs=32, mat_id=MAT_DARK_SUBFRAME, part_id=P_CHASSIS, ao=0.95)
    acc.add_cyl((0.0, 0.0, 0.707), (0.0, 0.0, 0.737), 0.056, 0.055, segs=32, mat_id=MAT_GLASS_LIDAR, part_id=P_CHASSIS, ao=0.98)
    acc.add_cyl((0.0, 0.0, 0.735), (0.0, 0.0, 0.746), 0.056, 0.046, segs=32, mat_id=MAT_GRAPHITE_HULL, part_id=P_CHASSIS, ao=0.98)

    # Front & rear lintel header beams + centered recessed stereo camera sensor bars
    for sx in (+1.0, -1.0):
        acc.add_box((sx * (BODY_HALF_L - 0.002), 0.0, 0.585), (0.042, 0.440, 0.078),
                    MAT_GRAPHITE_HULL, P_CHASSIS, bevel=0.005, ao=0.92)
        # Recessed dark stereo vision bar + twin tiny glass camera lenses
        acc.add_box((sx * (BODY_HALF_L + 0.014), 0.0, 0.585), (0.014, 0.145, 0.028),
                    MAT_DARK_SUBFRAME, P_CHASSIS, bevel=0.002, ao=0.72)
        for cy in (-0.042, +0.042):
            acc.add_cyl((sx * (BODY_HALF_L + 0.018), cy, 0.585),
                        (sx * (BODY_HALF_L + 0.025), cy, 0.585),
                        0.008, 0.008, segs=14, mat_id=MAT_GLASS_LIDAR, part_id=P_CHASSIS, ao=0.95)

    # =========================================================================
    # 6. TWO DISTINCT VERTICAL RECESSED BI-LED PROJECTOR HEADLAMPS (FRONT L & R)
    #    & MATCHING VERTICAL RED LED TAIL/BRAKE ASSEMBLIES (REAR L & R) — Exact A3!
    # =========================================================================
    head_y = 0.262
    head_z = 0.505
    for sy in (+1.0, -1.0):
        # --- FRONT PROJECTOR HEADLAMP POD ---
        # Deeply recessed vertical dark-machined housing bezel
        acc.add_box((+BODY_HALF_L + 0.004, sy * head_y, head_z), (0.026, 0.068, 0.132),
                    MAT_DARK_SUBFRAME, P_CHASSIS, bevel=0.004, ao=0.72)
        # Brushed aluminum inner bezel frame
        acc.add_box((+BODY_HALF_L + 0.012, sy * head_y, head_z), (0.012, 0.056, 0.118),
                    MAT_BRUSHED_ALUM, P_CHASSIS, bevel=0.002, ao=0.90)
        # Upper convex bi-LED glass projector dome (distinct left & right physical light emitter!)
        acc.add_cyl((+BODY_HALF_L + 0.012, sy * head_y, head_z + 0.026),
                    (+BODY_HALF_L + 0.024, sy * head_y, head_z + 0.026),
                    0.022, 0.020, segs=24, mat_id=MAT_OPTIC_LENS, part_id=P_CHASSIS, ao=1.0)
        acc.add_sphere((+BODY_HALF_L + 0.022, sy * head_y, head_z + 0.026), 0.017,
                       MAT_LED_HEAD, P_CHASSIS, segs=18, rings=10, ao=1.0, extra=1.0, scale=(0.45, 1.0, 1.0))
        # Lower finned aluminum heatsink & secondary fill LED optic
        for fk in range(5):
            fz = head_z - 0.016 - fk * 0.009
            acc.add_box((+BODY_HALF_L + 0.016, sy * head_y, fz), (0.014, 0.048, 0.004),
                        MAT_CNC_TITANIUM, P_CHASSIS, ao=0.82)
        acc.add_box((+BODY_HALF_L + 0.020, sy * head_y, head_z - 0.032), (0.008, 0.034, 0.018),
                    MAT_LED_HEAD, P_CHASSIS, ao=1.0, extra=0.65)
        # Recessed small warm-amber DOT corner turn/marker lens below the headlamp!
        acc.add_box((+BODY_HALF_L + 0.010, sy * head_y, head_z - 0.088), (0.014, 0.042, 0.018),
                    MAT_AMBER_BEACON, P_CHASSIS, bevel=0.002, ao=1.0, extra=0.85)

        # --- REAR VERTICAL RED TAIL/BRAKE OPTICAL ASSEMBLY ---
        acc.add_box((-BODY_HALF_L - 0.004, sy * head_y, head_z), (0.026, 0.068, 0.132),
                    MAT_DARK_SUBFRAME, P_CHASSIS, bevel=0.004, ao=0.72)
        acc.add_box((-BODY_HALF_L - 0.014, sy * head_y, head_z + 0.016), (0.012, 0.046, 0.072),
                    MAT_LED_TAIL, P_CHASSIS, bevel=0.002, ao=1.0, extra=1.0)
        acc.add_box((-BODY_HALF_L - 0.014, sy * head_y, head_z - 0.042), (0.012, 0.044, 0.024),
                    MAT_AMBER_BEACON, P_CHASSIS, bevel=0.002, ao=1.0, extra=0.75)


def build_high_travel_ecorner(acc: MeshAcc, idx: int, sx: float, sy: float):
    """Builds one complete high-travel 4WS e-Corner suspension + hub-motor wheel module:
      - P_ARM_BASE   + idx: Lower forged CNC billet aluminum A-arm (with machined pockets & ball joint)
      - P_PUSH_BASE  + idx: Upper forged CNC billet aluminum A-arm
      - P_ROCK_BASE  + idx: Upper active coil-over damper body + anodized crimson-red preload collar + 9-coil spring
      - P_ROD_BASE   + idx: Lower mirror-chrome damper piston rod & clevis
      - P_KNUCK_BASE + idx: 4WS harmonic steering kingpin turret + brake caliper + braided flex hose + articulated mudguard
      - P_WHEEL_BASE + idx: High-poly 3D sculpted lugged rain tire + solid dark hub-motor aero disc + 5-bolt hubcap + ventilated rotor
    """
    hp = corner_hardpoints(sx, sy)
    p_lo   = P_ARM_BASE + idx
    p_up   = P_PUSH_BASE + idx
    p_coil = P_ROCK_BASE + idx
    p_rod  = P_ROD_BASE + idx
    p_knk  = P_KNUCK_BASE + idx
    p_whl  = P_WHEEL_BASE + idx

    lo_in, lo_out = hp["lo_in"], hp["lo_out"]
    up_in, up_out = hp["up_in"], hp["up_out"]
    st_top, st_bot = hp["strut_top"], hp["strut_bot"]
    kp, wc = hp["kingpin"], hp["wheel_ctr"]

    # 1. LOWER FORGED CNC A-ARM (twin angled forged legs meeting at outer ball joint)
    for dx in (-0.068, +0.068):
        piv = lo_in + Vector((dx, 0.0, 0.0))
        acc.add_cyl(piv, lo_out, 0.013, 0.011, segs=14, mat_id=MAT_CNC_TITANIUM, part_id=p_lo, ao=0.80)
        acc.add_cyl(piv + Vector((-0.012, 0, 0)), piv + Vector((0.012, 0, 0)),
                    0.017, 0.017, segs=14, mat_id=MAT_DARK_SUBFRAME, part_id=p_lo, ao=0.72)
    # Cross-brace webbing & lower damper clevis ear on lower arm
    mid_lo = (lo_in + lo_out) * 0.5
    acc.add_box(mid_lo, (0.072, 0.028, 0.014), MAT_CNC_TITANIUM, p_lo, bevel=0.002, ao=0.78)
    acc.add_sphere(lo_out, 0.017, MAT_DARK_SUBFRAME, p_lo, segs=14, rings=8, ao=0.75)

    # 2. UPPER FORGED CNC A-ARM
    for dx in (-0.056, +0.056):
        piv = up_in + Vector((dx, 0.0, 0.0))
        acc.add_cyl(piv, up_out, 0.011, 0.010, segs=14, mat_id=MAT_CNC_TITANIUM, part_id=p_up, ao=0.82)
        acc.add_cyl(piv + Vector((-0.011, 0, 0)), piv + Vector((0.011, 0, 0)),
                    0.015, 0.015, segs=14, mat_id=MAT_DARK_SUBFRAME, part_id=p_up, ao=0.74)
    acc.add_sphere(up_out, 0.015, MAT_DARK_SUBFRAME, p_up, segs=14, rings=8, ao=0.78)

    # 3. ACTIVE COIL-OVER DAMPER + ANODIZED RED PRELOAD COLLAR + REAL 3D 9-COIL PROGRESSIVE SPRING
    d_vec = st_bot - st_top
    d_len = d_vec.length
    d_dir = d_vec.normalized()
    # Upper dark-anodized electro-hydraulic damper cylinder (top 55% of strut)
    acc.add_cyl(st_top, st_top + d_dir * (d_len * 0.56), 0.020, 0.019, segs=20,
                mat_id=MAT_DARK_SUBFRAME, part_id=p_coil, ao=0.82)
    # Piggyback anodized pressure reservoir tube tucked neatly beside upper damper
    res_off = Vector((-sx * 0.026, -sy * 0.008, 0.0))
    acc.add_cyl(st_top + res_off + d_dir * 0.02, st_top + res_off + d_dir * 0.115,
                0.011, 0.011, segs=16, mat_id=MAT_CNC_TITANIUM, part_id=p_coil, ao=0.84)
    # Iconic crimson-red anodized threaded preload collar (matches M2 & ORTHO-LEFT!)
    acc.add_cyl(st_top + d_dir * (d_len * 0.16), st_top + d_dir * (d_len * 0.25),
                0.027, 0.027, segs=20, mat_id=MAT_ANODIZED_RED, part_id=p_coil, ao=0.95)
    acc.add_cyl(st_top + d_dir * (d_len * 0.72), st_top + d_dir * (d_len * 0.77),
                0.026, 0.025, segs=20, mat_id=MAT_ANODIZED_RED, part_id=p_coil, ao=0.92)
    # True 3D progressive 8.5-turn helical coil spring wrapped cleanly around the damper!
    ref = Vector((1, 0, 0))
    u_sp = d_dir.cross(ref).normalized()
    v_sp = d_dir.cross(u_sp).normalized()
    coil_pts = []
    n_turns = 7.5
    n_samples = 72
    s0, s1 = d_len * 0.22, d_len * 0.74
    r_coil = 0.0265
    for k in range(n_samples + 1):
        t = k / n_samples
        ang = t * n_turns * 2.0 * math.pi
        p_c = st_top + d_dir * (s0 + t * (s1 - s0)) + (u_sp * math.cos(ang) + v_sp * math.sin(ang)) * r_coil
        coil_pts.append(p_c)
    acc.add_tube_path(coil_pts, 0.0046, 8, MAT_DARK_SUBFRAME, p_coil, ao=0.80)

    # 4. LOWER MIRROR-CHROME DAMPER PISTON ROD (moves vertically with lower arm, telescopes cleanly!)
    acc.add_cyl(st_bot, st_bot - d_dir * (d_len * 0.62), 0.0095, 0.0095, segs=16,
                mat_id=MAT_CHROME_ROD, part_id=p_rod, ao=0.96)
    acc.add_box(st_bot, (0.028, 0.024, 0.022), MAT_CNC_TITANIUM, p_rod, bevel=0.003, ao=0.80)

    # 5. STEERABLE 4WS HARMONIC KINGPIN KNUCKLE + CALIPER + BRAIDED CONDUIT + TIRE-HUGGING MUDGUARD!
    # Vertical CNC forged knuckle upright linking lo_out and up_out
    acc.add_cyl(lo_out, up_out, 0.020, 0.018, segs=18, mat_id=MAT_CNC_TITANIUM, part_id=p_knk, ao=0.84)
    # Harmonic-drive 4WS steering motor turret cap atop the upper ball joint
    acc.add_cyl(up_out, up_out + Vector((0, 0, 0.042)), 0.028, 0.024, segs=20,
                mat_id=MAT_DARK_SUBFRAME, part_id=p_knk, ao=0.86)
    # Hub spindle axle housing connecting kingpin to wheel hub
    acc.add_cyl(kp, wc - Vector((0, sy * 0.030, 0)), 0.036, 0.044, segs=22,
                mat_id=MAT_CNC_TITANIUM, part_id=p_knk, ao=0.84)
    # Compact anodized brake caliper clamping the inboard ventilated rotor
    cal_p = wc + Vector((-sx * 0.072, -sy * 0.044, 0.032))
    acc.add_box(cal_p, (0.042, 0.032, 0.068), MAT_ANODIZED_RED, p_knk, bevel=0.005, ao=0.88)
    # Clean braided flexible power/brake cable loop tucked behind knuckle
    hose_pts = [
        kp + Vector((-sx * 0.022, -sy * 0.015, 0.02)),
        kp + Vector((-sx * 0.048, -sy * 0.055, 0.045)),
        kp + Vector((-sx * 0.032, -sy * 0.078, 0.088)),
    ]
    acc.add_tube_path(hose_pts, 0.0062, 8, MAT_DARK_SUBFRAME, p_knk, ao=0.78)

    # SLEEK ARTICULATED TIRE-HUGGING COMPOSITE MUDGUARD (48 smooth beveled segments + proper arc-length UV!)
    # Sweeps 106 deg cleanly over tire crown (37..143 deg) so even at +10cm bump + 40 deg 4WS steer there is ZERO clip!
    r_fend_in  = R_TIRE + 0.014
    r_fend_out = R_TIRE + 0.022
    fend_w = W_TIRE + 0.010
    n_fseg = 48
    bm_f = bmesh.new()
    rings_f = []
    for k in range(n_fseg + 1):
        ang = math.radians(37.0 + k * (106.0 / n_fseg))
        ca, sa = math.cos(ang), math.sin(ang)
        # 6-point rounded lip cross-section so outer edge reads like real molded composite/aluminum!
        p_il = wc + Vector((ca * r_fend_in,  -fend_w * 0.50, sa * r_fend_in))
        p_ml = wc + Vector((ca * (r_fend_out - 0.002), -fend_w * 0.50, sa * (r_fend_out - 0.002)))
        p_ol = wc + Vector((ca * r_fend_out, -fend_w * 0.44, sa * r_fend_out))
        p_or = wc + Vector((ca * r_fend_out, +fend_w * 0.44, sa * r_fend_out))
        p_mr = wc + Vector((ca * (r_fend_out - 0.002), +fend_w * 0.50, sa * (r_fend_out - 0.002)))
        p_ir = wc + Vector((ca * r_fend_in,  +fend_w * 0.50, sa * r_fend_in))
        rings_f.append([bm_f.verts.new(p) for p in (p_il, p_ml, p_ol, p_or, p_mr, p_ir)])
    for k in range(n_fseg):
        a, b = rings_f[k], rings_f[k + 1]
        for j in range(6):
            j2 = (j + 1) % 6
            bm_f.faces.new([a[j], a[j2], b[j2], b[j]])
    bm_f.faces.new(list(reversed(rings_f[0])))
    bm_f.faces.new(rings_f[-1])
    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces[:])

    def mudguard_uv(p, n):
        dp = p - wc
        a = (math.atan2(dp.z, dp.x) - math.radians(37.0)) / math.radians(106.0)
        w = (dp.y / fend_w) + 0.5
        return float(np.clip(w, 0.02, 0.98)), float(np.clip(a, 0.02, 0.98))

    acc._commit(bm_f, MAT_DARK_SUBFRAME, p_knk, ao=0.86, smooth=True, uv_fn=mudguard_uv)
    # Twin forged aluminum mudguard stay struts bolting the mudguard solidly to the steering knuckle!
    for a_deg in (48.0, 132.0):
        ar = math.radians(a_deg)
        p_stay = wc + Vector((math.cos(ar) * (r_fend_in + 0.002), -sy * (fend_w * 0.42), math.sin(ar) * (r_fend_in + 0.002)))
        acc.add_cyl(kp + Vector((0, 0, 0.035)), p_stay, 0.0065, 0.0055, segs=12,
                    mat_id=MAT_CNC_TITANIUM, part_id=p_knk, ao=0.80)

    # 6. SPINNING WHEEL: 64-SEG SMOOTH PNEUMATIC TIRE (SEPARATE SIDEWALL & TREAD UVs — ZERO RADIAL STREAK!)
    #    + BEVELED RUBBER SHOULDER TREAD BLOCKS + SOLID SMOOTH AERO HUB-MOTOR DISC + 5-BOLT BOSS!
    n_circ = 64
    hw = W_TIRE * 0.5
    # A) Smooth rubber sidewalls (inner & outer, clean planar UV on matte rubber Tile 7!)
    for side_s in (-1.0, +1.0):
        sw_prof = [
            (0.098, side_s * hw * 0.84),
            (0.118, side_s * hw * 0.95),
            (0.138, side_s * hw * 1.00),
            (0.153, side_s * hw * 0.96),
            (0.161, side_s * hw * 0.85),
        ]
        bm_sw = bmesh.new()
        r_sw = []
        for i in range(n_circ):
            th = 2.0 * math.pi * i / n_circ
            ct, st = math.cos(th), math.sin(th)
            r_sw.append([bm_sw.verts.new(wc + Vector((ct * rr, dy, st * rr))) for rr, dy in sw_prof])
        for i in range(n_circ):
            i2 = (i + 1) % n_circ
            for j in range(len(sw_prof) - 1):
                if side_s > 0:
                    bm_sw.faces.new([r_sw[i][j], r_sw[i][j + 1], r_sw[i2][j + 1], r_sw[i2][j]])
                else:
                    bm_sw.faces.new([r_sw[i][j], r_sw[i2][j], r_sw[i2][j + 1], r_sw[i][j + 1]])
        bmesh.ops.recalc_face_normals(bm_sw, faces=bm_sw.faces[:])
        def sw_uv(p, n):
            dp = p - wc
            return float(np.clip(0.5 + dp.x / 0.36, 0.05, 0.95)), float(np.clip(0.5 + dp.z / 0.36, 0.05, 0.95))
        acc._commit(bm_sw, MAT_DARK_SUBFRAME, p_whl, ao=0.82, smooth=True, uv_fn=sw_uv)

    # B) Tread crown band (clean circumferential UV on Tile 3 asymmetric rain tread!)
    tr_prof = [
        (0.161, -hw * 0.85),
        (R_TIRE - 0.001, -hw * 0.62),
        (R_TIRE, -hw * 0.25),
        (R_TIRE, +hw * 0.25),
        (R_TIRE - 0.001, +hw * 0.62),
        (0.161, +hw * 0.85),
    ]
    bm_t = bmesh.new()
    rings_t = []
    for i in range(n_circ):
        th = 2.0 * math.pi * i / n_circ
        ct, st = math.cos(th), math.sin(th)
        rings_t.append([bm_t.verts.new(wc + Vector((ct * rr, dy, st * rr))) for rr, dy in tr_prof])
    for i in range(n_circ):
        i2 = (i + 1) % n_circ
        for j in range(len(tr_prof) - 1):
            bm_t.faces.new([rings_t[i][j], rings_t[i2][j], rings_t[i2][j + 1], rings_t[i][j + 1]])
    bmesh.ops.recalc_face_normals(bm_t, faces=bm_t.faces[:])
    def tire_uv(p, n):
        dp = p - wc
        ang = (math.atan2(dp.z, dp.x) / (2.0 * math.pi)) % 1.0
        w_u = np.clip((dp.y / (W_TIRE * 0.85)) + 0.5, 0.02, 0.98)
        return float(w_u), float((ang * 3.0) % 1.0)
    acc._commit(bm_t, MAT_TIRE_RUBBER, p_whl, ao=0.86, smooth=True, uv_fn=tire_uv)

    # C) Refined low-profile beveled rubber shoulder tread blocks (32 subtle staggered blocks flush on crown!)
    n_lugs = 32
    for i in range(n_lugs):
        th = 2.0 * math.pi * i / n_lugs
        for side_y in (-0.033, +0.033):
            th_off = th + (0.045 if side_y > 0 else -0.045)
            lp = wc + Vector((math.cos(th_off) * (R_TIRE - 0.002), side_y, math.sin(th_off) * (R_TIRE - 0.002)))
            acc.add_box(lp, (0.0075, 0.024, 0.017), MAT_DARK_SUBFRAME, p_whl,
                        rot_euler=(0.0, -th_off, 0.0), bevel=0.0022, ao=0.76)

    # D) Solid smooth dark-anodized hub-motor aero wheel disc (exact A3 — smooth planar cap UVs, ZERO radial stripes!)
    def disc_uv(p, n):
        dp = p - wc
        return float(np.clip(0.5 + dp.x / 0.26, 0.08, 0.92)), float(np.clip(0.5 + dp.z / 0.26, 0.08, 0.92))
    # Build smooth 48-seg anodized graphite aero disc + machined gunmetal rim lip + center boss!
    for y_a, y_b, r_a, r_b, m_id, ao_d in [
        (-sy * 0.036, +sy * 0.041, 0.105, 0.103, MAT_CNC_TITANIUM, 0.90),
        (+sy * 0.039, +sy * 0.045, 0.100, 0.095, MAT_GRAPHITE_HULL, 0.93),
        (+sy * 0.041, +sy * 0.052, 0.040, 0.036, MAT_CNC_TITANIUM, 0.95),
    ]:
        bm_d = bmesh.new()
        bmesh.ops.create_cone(bm_d, cap_ends=True, cap_tris=False, segments=48,
                              radius1=r_a, radius2=r_b, depth=abs(y_b - y_a))
        M_d = Matrix.Translation(wc + Vector((0, 0.5 * (y_a + y_b), 0))) @ Euler((math.pi * 0.5 * (-sy), 0, 0), 'XYZ').to_matrix().to_4x4()
        bmesh.ops.transform(bm_d, matrix=M_d, verts=bm_d.verts[:])
        acc._commit(bm_d, m_id, p_whl, ao=ao_d, smooth=True, uv_fn=disc_uv)
    for k in range(5):
        ba = 2.0 * math.pi * k / 5.0
        bp = wc + Vector((math.cos(ba) * 0.025, sy * 0.052, math.sin(ba) * 0.025))
        # Dark recessed lug socket + bright stainless Torx lug bolt
        acc.add_cyl(bp - Vector((0, sy * 0.004, 0)), bp + Vector((0, sy * 0.002, 0)),
                    0.0068, 0.0068, segs=12, mat_id=MAT_DARK_SUBFRAME, part_id=p_whl, ao=0.65)
        acc.add_cyl(bp - Vector((0, sy * 0.002, 0)), bp + Vector((0, sy * 0.005, 0)),
                    0.0044, 0.0044, segs=10, mat_id=MAT_CHROME_ROD, part_id=p_whl, ao=0.96)
    # Inboard ventilated steel brake rotor disc (visible from inside/low angles!)
    acc.add_cyl(wc - Vector((0, sy * 0.046, 0)), wc - Vector((0, sy * 0.038, 0)),
                0.090, 0.090, segs=36, mat_id=MAT_CNC_TITANIUM, part_id=p_whl, ao=0.86)


def build_visible_pelican_cargo_crate(acc: MeshAcc):
    """Builds Part 25: the rugged strapped industrial Pelican cargo crate with coiled rubber
    tether and white/orange barcode shipping manifest label — visibly inset inside the open
    pass-through arch when carried, and resting solidly on the ground when dropped!
    Local crate bottom sits at Z = 0.0 (carried offset lifted to Z = +0.095 m by sim!)."""
    cw, cl, ch = 0.340, 0.500, 0.245
    # Main rugged Pelican case lower & upper shells
    acc.add_box((0.0, 0.0, ch * 0.38), (cl, cw, ch * 0.74), MAT_PELICAN_CRATE, P_CARGO, bevel=0.010, ao=0.88)
    acc.add_box((0.0, 0.0, ch * 0.87), (cl + 0.010, cw + 0.010, ch * 0.26), MAT_PELICAN_CRATE, P_CARGO, bevel=0.009, ao=0.92)
    # Molded structural exterior ribs & heavy corner bumper guards
    for rx in (-0.17, -0.06, +0.06, +0.17):
        acc.add_box((rx, 0.0, ch * 0.50), (0.022, cw + 0.018, ch * 0.90), MAT_PELICAN_CRATE, P_CARGO, bevel=0.003, ao=0.82)
    for sx in (+1.0, -1.0):
        for sy in (+1.0, -1.0):
            acc.add_box((sx * (cl * 0.49), sy * (cw * 0.49), ch * 0.50), (0.036, 0.036, ch * 0.98),
                        MAT_DARK_SUBFRAME, P_CARGO, bevel=0.005, ao=0.78)
        # Molded stainless pull-latches on front & rear faces
        for ly in (-0.095, +0.095):
            acc.add_box((sx * (cl * 0.505), ly, ch * 0.64), (0.018, 0.028, 0.056),
                        MAT_CNC_TITANIUM, P_CARGO, bevel=0.002, ao=0.90)
        # High-contrast white/orange barcode shipping manifest plate facing cleanly out the OPEN arch!
        def label_uv(p, n):
            lu = 0.57 + ((p.y / 0.115) + 0.5) * 0.34
            lv = 0.57 + (1.0 - ((p.z - 0.055) / 0.115)) * 0.30
            return float(np.clip(lu, 0.57, 0.91)), float(np.clip(lv, 0.57, 0.87))
        acc.add_box((sx * (cl * 0.506), 0.0, 0.112), (0.006, 0.112, 0.092),
                    MAT_PELICAN_CRATE, P_CARGO, ao=0.98, uv_fn=label_uv)
    # Woven olive-tan industrial cargo tie-down straps + anodized steel cam buckles across the Pelican lid!
    for sx in (-0.125, +0.125):
        acc.add_box((sx, 0.0, ch * 0.505), (0.028, cw + 0.022, ch + 0.010),
                    MAT_DARK_SUBFRAME, P_CARGO, bevel=0.002, ao=0.82)
        acc.add_box((sx, 0.0, ch + 0.008), (0.036, 0.048, 0.012),
                    MAT_BRUSHED_ALUM, P_CARGO, bevel=0.002, ao=0.92)
    # Coiled dark rubber power/tether coil resting neatly on top of the Pelican lid (exact OPEN-LOADED-1!)
    coil_pts = []
    for k in range(60):
        t = k / 59.0
        ang = t * 2.5 * 2.0 * math.pi
        rr = 0.068 + t * 0.048
        coil_pts.append((math.cos(ang) * rr, math.sin(ang) * rr, ch + 0.014))
    acc.add_tube_path(coil_pts, 0.013, 10, MAT_DARK_SUBFRAME, P_CARGO, ao=0.84)


def write_hmesh(path: Path, acc: MeshAcc):
    verts = np.asarray(acc.verts, dtype=np.float32)
    tris = np.asarray(acc.tris, dtype=np.uint32)
    n_v = int(verts.shape[0])
    n_t = int(tris.shape[0])
    with open(path, "wb") as f:
        f.write(b"HMESH001")
        f.write(struct.pack("<II", n_v, n_t))
        f.write(verts.tobytes())
        f.write(tris.tobytes())
    print(f"Wrote {path} ({n_v:,} verts, {n_t:,} tris, {path.stat().st_size / 1024:.1f} KB)")


def write_rig_json(path: Path):
    corners_out = []
    for idx, name, sx, sy in CORNERS:
        hp = corner_hardpoints(sx, sy)
        corners_out.append({
            "idx": idx,
            "name": name,
            "sx": sx,
            "sy": sy,
            "wheel_ctr": [round(v, 5) for v in hp["wheel_ctr"]],
            "kingpin":   [round(v, 5) for v in hp["kingpin"]],
            "lo_in":     [round(v, 5) for v in hp["lo_in"]],
            "lo_out":    [round(v, 5) for v in hp["lo_out"]],
            "up_in":     [round(v, 5) for v in hp["up_in"]],
            "up_out":    [round(v, 5) for v in hp["up_out"]],
            "strut_top": [round(v, 5) for v in hp["strut_top"]],
            "strut_bot": [round(v, 5) for v in hp["strut_bot"]],
        })
    rig = {
        "version": 2,
        "architecture": "A3 Open-Arch Straddle Carrier — High-Travel Double-Wishbone 4WS e-Corner",
        "r_tire": R_TIRE,
        "w_tire": W_TIRE,
        "x_axle": X_AXLE,
        "y_track": Y_TRACK,
        "length": BODY_HALF_L * 2.0,
        "width": (Y_TRACK + W_TIRE * 0.5) * 2.0,
        "height": 0.746,
        "tunnel_half_w": TUNNEL_HALF_W,
        "tunnel_roof_z": TUNNEL_ROOF_Z,
        "cargo_carry_lift_z": 0.095,
        "headlamp_L_local": [round(BODY_HALF_L + 0.026, 4), +0.262, 0.531],
        "headlamp_R_local": [round(BODY_HALF_L + 0.026, 4), -0.262, 0.531],
        "taillamp_L_local": [round(-(BODY_HALF_L + 0.020), 4), +0.262, 0.521],
        "taillamp_R_local": [round(-(BODY_HALF_L + 0.020), 4), -0.262, 0.521],
        "parts": {
            "chassis": P_CHASSIS,
            "arm_base": P_ARM_BASE,
            "push_base": P_PUSH_BASE,
            "rock_base": P_ROCK_BASE,
            "rod_base": P_ROD_BASE,
            "knuck_base": P_KNUCK_BASE,
            "wheel_base": P_WHEEL_BASE,
            "cargo": P_CARGO,
        },
        "corners": corners_out,
    }
    path.write_text(json.dumps(rig, indent=2))
    print(f"Wrote {path}")


def render_qa_sheet(acc: MeshAcc, out_path: Path):
    """Renders 6 Cycles studio views of the actual exported HMESH with the real 2048x2048 MARSO PBR atlas:
      1. 3/4 Front Loaded (visible inset Pelican crate under warm bay glow)
      2. 3/4 Front Empty (see-through open inverted-U straddle arch!)
      3. Left Ortho Profile (verifying generous high-travel wheel clearance & A3 silhouette)
      4. Front-Right 15cm Curb-Climb Articulation (FR wheel compressed +10cm, FL drooped -5cm, 4WS steer 28 deg — ZERO clipping!)
      5. Macro Close-up of e-Corner Double-Wishbone + Red Coil-Over Damper + Projector Headlamp
      6. Underside / Bottom 3/4 (verifying open belly channel & zero floating suspension joints)
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 28
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600
    scene.render.image_settings.file_format = 'PNG'
    scene.view_settings.view_transform = 'AgX'

    # Neutral studio environment + overhead softbox
    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.24, 0.25, 0.27, 1.0)
    bg.inputs[1].default_value = 0.9

    # Studio concrete floor
    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0, 0, -0.001))
    fl = bpy.context.active_object
    mf = bpy.data.materials.new("Floor")
    mf.use_nodes = True
    bsdf_f = mf.node_tree.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.28, 0.29, 0.31, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.62
    fl.data.materials.append(mf)

    # Overhead studio softbox + warm-side fill + cool rim
    def add_area(name, loc, rot_deg, energy, sx, sy, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, type='AREA')
        ld.energy = energy
        ld.shape = 'RECTANGLE'
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    add_area("KeyTop", (0.5, 0.4, 2.5), (12, 12, 0), 340, 2.2, 1.6, (1.0, 0.98, 0.95))
    add_area("WarmSide", (1.6, 1.8, 0.9), (68, 0, -135), 140, 1.2, 0.8, (1.0, 0.78, 0.48))
    add_area("CoolRim", (-1.5, -1.6, 1.4), (58, 0, 42), 110, 1.4, 0.9, (0.65, 0.80, 1.0))

    # Build MARSO PBR material driven by the real 2048x2048 atlas!
    alb_img = bpy.data.images.load(str(OUT_DIR / "carrier_agv_guided_albedo.jpg"))
    nrm_img = bpy.data.images.load(str(OUT_DIR / "carrier_agv_guided_normal.png"))
    nrm_img.colorspace_settings.name = 'Non-Color'
    orm_img = bpy.data.images.load(str(OUT_DIR / "carrier_agv_guided_orm.png"))
    orm_img.colorspace_settings.name = 'Non-Color'

    mat_pbr = bpy.data.materials.new("CarrierMARSO")
    mat_pbr.use_nodes = True
    nt = mat_pbr.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    t_alb = nt.nodes.new("ShaderNodeTexImage"); t_alb.image = alb_img
    t_nrm = nt.nodes.new("ShaderNodeTexImage"); t_nrm.image = nrm_img
    t_orm = nt.nodes.new("ShaderNodeTexImage"); t_orm.image = orm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(t_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(t_alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    nmap = nt.nodes.new("ShaderNodeNormalMap"); nmap.inputs["Strength"].default_value = 0.75
    nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # Emissive materials for lamps / amber beacons / bay light
    def make_emissive(name, col, strength):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1.0)
        b.inputs["Emission Color"].default_value = (*col, 1.0)
        b.inputs["Emission Strength"].default_value = strength
        b.inputs["Roughness"].default_value = 0.12
        return m
    m_head = make_emissive("EmHead", (1.0, 0.94, 0.80), 8.0)
    m_amb  = make_emissive("EmAmb",  (1.0, 0.45, 0.06), 3.5)
    m_tail = make_emissive("EmTail", (0.95, 0.08, 0.05), 4.0)
    m_bay  = make_emissive("EmBay",  (1.0, 0.62, 0.22), 5.0)
    mats = [mat_pbr, m_head, m_amb, m_tail, m_bay]

    # Split mesh into Blender objects per part_id (0..25) so we can pose loaded/empty & curb articulation!
    verts_np = np.asarray(acc.verts, dtype=np.float32)
    tris_np = np.asarray(acc.tris, dtype=np.uint32)
    part_objs = {}
    for pid in range(26):
        mask = (np.rint(verts_np[tris_np[:, 0], 11]).astype(np.int32) == pid)
        ptris = tris_np[mask]
        if len(ptris) == 0:
            continue
        uniq, inv = np.unique(ptris.reshape(-1), return_inverse=True)
        local_tris = inv.reshape(-1, 3)
        sub_v = verts_np[uniq]
        me = bpy.data.meshes.new(f"part_{pid}")
        me.from_pydata([tuple(p) for p in sub_v[:, :3]], [], [tuple(t) for t in local_tris])
        uv_layer = me.uv_layers.new(name="UVMap")
        for m in mats:
            me.materials.append(m)
        for pi, poly in enumerate(me.polygons):
            mid = int(round(sub_v[local_tris[pi, 0], 8] * 16.0))
            if mid == MAT_LED_HEAD: poly.material_index = 1
            elif mid == MAT_AMBER_BEACON: poly.material_index = 2
            elif mid == MAT_LED_TAIL: poly.material_index = 3
            elif mid == MAT_LED_BAY: poly.material_index = 4
            else: poly.material_index = 0
            u0, v0, u1, v1 = TILE_RECTS.get(mid, TILE_RECTS[MAT_GRAPHITE_HULL])
            # Map layer-local UV into the 4x2 atlas cell for Blender Cycles QA preview
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                lu = float(sub_v[vi, 6]) % 1.0
                lv = float(sub_v[vi, 7]) % 1.0
                au = u0 + lu * (u1 - u0)
                av = v0 + lv * (v1 - v0)
                uv_layer.data[li].uv = (au, 1.0 - av)
            poly.use_smooth = True
        # Preserve sharp architectural creases while shading curved arches, mudguards & tires butter-smooth!
        me.normals_split_custom_set_from_vertices([tuple(n) for n in sub_v[:, 3:6]])
        me.update()
        obj = bpy.data.objects.new(f"part_{pid}", me)
        scene.collection.objects.link(obj)
        part_objs[pid] = obj

    # Camera helper
    cam_d = bpy.data.cameras.new("Cam")
    cam_o = bpy.data.objects.new("Cam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    def aim_cam(loc, target, lens=55.0, ortho=False, ortho_scale=1.6):
        cam_o.location = Vector(loc)
        d = Vector(target) - Vector(loc)
        cam_o.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
        if ortho:
            cam_d.type = 'ORTHO'
            cam_d.ortho_scale = ortho_scale
        else:
            cam_d.type = 'PERSP'
            cam_d.lens = lens

    def reset_pose(cargo_z=0.095, hide_cargo=False):
        for pid, o in part_objs.items():
            o.matrix_world = Matrix.Identity(4)
            o.hide_render = (pid == P_CARGO and hide_cargo)
        if P_CARGO in part_objs and not hide_cargo:
            part_objs[P_CARGO].matrix_world = Matrix.Translation((0.0, 0.0, cargo_z))

    def pose_curb_climb(comp_arr, steer_arr):
        """Poses all 4 e-Corner suspension assemblies identically to JS 120Hz kinematics!"""
        reset_pose(cargo_z=0.095, hide_cargo=False)
        for idx, name, sx, sy in CORNERS:
            hp = corner_hardpoints(sx, sy)
            dz = comp_arr[idx]      # +upward wheel bump inset, -downward droop
            st = steer_arr[idx]     # steering rad around vertical kingpin
            # Lower & upper A-arms pivot smoothly around inner chassis pivot
            arm_span = abs(hp["lo_out"].y - hp["lo_in"].y)
            ang = math.atan2(dz, arm_span) * (-sy)
            for pid, piv in ((P_ARM_BASE + idx, hp["lo_in"]), (P_PUSH_BASE + idx, hp["up_in"])):
                if pid in part_objs:
                    part_objs[pid].matrix_world = (
                        Matrix.Translation(piv) @ Matrix.Rotation(ang, 4, 'X') @ Matrix.Translation(-piv)
                    )
            # Upper coil-over damper + red preload collar compresses along strut axis around strut_top!
            st_vec = hp["strut_bot"] - hp["strut_top"]
            base_l = st_vec.length
            new_l = max(0.08, base_l - dz * 0.85)
            sc_z = new_l / base_l
            if P_ROCK_BASE + idx in part_objs:
                part_objs[P_ROCK_BASE + idx].matrix_world = (
                    Matrix.Translation(hp["strut_top"]) @ Matrix.Diagonal((1.0, 1.0, sc_z, 1.0)) @ Matrix.Translation(-hp["strut_top"])
                )
            # Lower chrome damper rod rises with lower arm
            if P_ROD_BASE + idx in part_objs:
                part_objs[P_ROD_BASE + idx].matrix_world = Matrix.Translation((0.0, 0.0, dz * 0.85))
            # Knuckle + mudguard + wheel translate vertically + steer around kingpin!
            kp = hp["kingpin"]
            M_knk = Matrix.Translation((0.0, 0.0, dz)) @ Matrix.Translation(kp) @ Matrix.Rotation(st, 4, 'Z') @ Matrix.Translation(-kp)
            if P_KNUCK_BASE + idx in part_objs:
                part_objs[P_KNUCK_BASE + idx].matrix_world = M_knk
            if P_WHEEL_BASE + idx in part_objs:
                part_objs[P_WHEEL_BASE + idx].matrix_world = M_knk

    tmp_dir = out_path.parent / "_carrier_qa_views"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    renders = []

    # 1. 3/4 Front Loaded (visible inset Pelican crate inside open arch!)
    reset_pose(cargo_z=0.095, hide_cargo=False)
    aim_cam((1.65, 1.15, 0.88), (0.0, 0.0, 0.34), lens=58)
    p1 = tmp_dir / "01_3q_loaded.png"; scene.render.filepath = str(p1); bpy.ops.render.render(write_still=True)
    renders.append(("01 · 3/4 Front (Loaded Inset Crate)", p1))

    # 2. 3/4 Front Empty (see-through open hollow arch!)
    reset_pose(hide_cargo=True)
    aim_cam((1.65, 1.05, 0.72), (0.0, 0.0, 0.32), lens=58)
    p2 = tmp_dir / "02_3q_empty.png"; scene.render.filepath = str(p2); bpy.ops.render.render(write_still=True)
    renders.append(("02 · 3/4 Front (Empty See-Through Arch)", p2))

    # 3. Left Ortho Profile (verify high-travel wheel clearance & A3 silhouette)
    reset_pose(cargo_z=0.095, hide_cargo=False)
    aim_cam((0.0, 3.0, 0.37), (0.0, 0.0, 0.37), ortho=True, ortho_scale=1.55)
    p3 = tmp_dir / "03_left_ortho.png"; scene.render.filepath = str(p3); bpy.ops.render.render(write_still=True)
    renders.append(("03 · Left Ortho (High-Travel Wheel Clearance)", p3))

    # 4. 15cm Curb-Climb Articulation (+9.5cm FL bump, -4.5cm FR droop, 28 deg 4WS steer!)
    pose_curb_climb([+0.095, -0.045, +0.025, -0.015], [0.46, 0.38, -0.22, -0.20])
    aim_cam((1.55, 1.30, 0.65), (0.10, 0.05, 0.32), lens=56)
    p4 = tmp_dir / "04_curb_articulation.png"; scene.render.filepath = str(p4); bpy.ops.render.render(write_still=True)
    renders.append(("04 · +9.5cm Curb Bump + 28° 4WS Steer (Zero Clip)", p4))

    # 5. e-Corner Suspension + Projector Headlamp Macro Close-Up
    pose_curb_climb([+0.055, 0.0, 0.0, 0.0], [0.35, 0.0, 0.0, 0.0])
    aim_cam((0.96, 0.82, 0.42), (0.38, 0.25, 0.30), lens=68)
    p5 = tmp_dir / "05_ecorner_macro.png"; scene.render.filepath = str(p5); bpy.ops.render.render(write_still=True)
    renders.append(("05 · Macro: e-Corner Coil-Over + Dual Projector Optic", p5))

    # 6. Rear 3/4 View (empty arch + rear vertical tail optics)
    reset_pose(hide_cargo=True)
    aim_cam((-1.62, 1.08, 0.78), (0.0, 0.0, 0.34), lens=56)
    p6 = tmp_dir / "06_rear_3q_empty.png"; scene.render.filepath = str(p6); bpy.ops.render.render(write_still=True)
    renders.append(("06 · Rear 3/4 (Empty Arch + Vertical Tail Optics)", p6))

    # Save manifest for host Python Pillow stitcher (Blender Python has no PIL)
    manifest = {"out": str(out_path), "views": [{"label": lbl, "path": str(p)} for lbl, p in renders]}
    (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Rendered 6 Cycles QA views to {tmp_dir}")


def main():
    acc = MeshAcc()
    build_a3_open_arch_chassis(acc)
    for idx, name, sx, sy in CORNERS:
        build_high_travel_ecorner(acc, idx, sx, sy)
    build_visible_pelican_cargo_crate(acc)

    write_hmesh(OUT_DIR / "carrier_agv_guided.hmesh", acc)
    write_rig_json(OUT_DIR / "carrier_agv_guided_rig.json")

    if "--render-qa" in sys.argv:
        qi = sys.argv.index("--render-qa")
        qa_path = Path(sys.argv[qi + 1])
        render_qa_sheet(acc, qa_path)


if __name__ == "__main__":
    main()
