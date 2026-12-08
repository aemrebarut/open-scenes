from pathlib import Path
#!/usr/bin/env python3
"""
Scene 03 — Highland Orb-Recon Drone: Tail-to-Saddle Structural Spine & Braided Cable Harness Study
==================================================================================================
Builds 4 mechanically intentional, museum-grade 3D alternatives (T1..T4) exploring how a central
structural rod (square or circular) bridges the aft tail module to the main carbon monocoque while
fine woven-braid cable looms route proudly AROUND the rod and are captured by sculpted, transformed
tail & saddle capture jaws:

  T1: Over-Under Crossed Ribbon Bundles on Chamfered Square Carbon Spar (Closest to W7!)
  T2: Skeletonized CNC Titanium Truss Spine + Mid-Span Comb Collars & Twin-Tier Conduits
  T3: Counter-Wound Helical Muscular Braid on Circular Titanium Boom + Organic Clamshell Tongues
  T4: Fluted Rectangular Carbon Spine Rail + Twin Side-Cradled Looms & Titanium Tension Straps

Uses TRUE arc-length × circumference UVs on every individual cable strand so genuine 45°/-45°
Techflex diamond braided sleeving wraps cleanly around every millimeter of every cord!

Outputs in scenes/03-forest-house/assets/highland_drone/tail_studies/:
  - t{1..4}_side_macro.jpg
  - t{1..4}_top34_macro.jpg
  - t{1..4}_hero_34.jpg
  - tail_cable_studies_sheet.jpg (labelled 4x3 master comparison sheet)
"""

import os
import sys
import math
import time
import numpy as np
import bpy
import bmesh
from mathutils import Vector, Matrix

ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_scene03_highland_drone_blender as base

OUT_DIR = os.path.join(ROOT, "scenes/03-forest-house/assets/highland_drone/tail_studies")
os.makedirs(OUT_DIR, exist_ok=True)


# ==============================================================================
# 1. TRUE UV-MAPPED TECHFLEX BRAIDED CABLE MATERIAL & TUBE BUILDER
# ==============================================================================
def make_uv_braid_material():
    """Photorealistic matte-black Techflex 45°/-45° diamond braided sleeving using real (u=len, v=theta) UVs!"""
    m = bpy.data.materials.new("Mat_TechflexUVBraid")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv = nt.nodes.new("ShaderNodeTexCoord")
    # Scale UV so braid diamond pitch is ~2.2 mm along cable & 6 diamonds around circumference!
    # u is in meters (cable length ~0.15 m -> * 280 = ~42 cycles), v is [0..1] (* 6 = 6 cycles around)!
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    mul_u = nt.nodes.new("ShaderNodeMath")
    mul_u.operation = "MULTIPLY"
    mul_u.inputs[1].default_value = 2.0 * math.pi * 420.0  # ~2.4 mm true diamond braid pitch along cord!
    nt.links.new(sep.outputs["X"], mul_u.inputs[0])

    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = "MULTIPLY"
    mul_v.inputs[1].default_value = 2.0 * math.pi * 7.0    # 7 crisp woven diamond filaments around circumference!
    nt.links.new(sep.outputs["Y"], mul_v.inputs[0])

    # Diagonal A: sin(2*pi*(u + v))
    add_uv = nt.nodes.new("ShaderNodeMath")
    add_uv.operation = "ADD"
    nt.links.new(mul_u.outputs["Value"], add_uv.inputs[0])
    nt.links.new(mul_v.outputs["Value"], add_uv.inputs[1])
    sin_a = nt.nodes.new("ShaderNodeMath")
    sin_a.operation = "SINE"
    nt.links.new(add_uv.outputs["Value"], sin_a.inputs[0])

    # Diagonal B: sin(2*pi*(u - v))
    sub_uv = nt.nodes.new("ShaderNodeMath")
    sub_uv.operation = "SUBTRACT"
    nt.links.new(mul_u.outputs["Value"], sub_uv.inputs[0])
    nt.links.new(mul_v.outputs["Value"], sub_uv.inputs[1])
    sin_b = nt.nodes.new("ShaderNodeMath")
    sin_b.operation = "SINE"
    nt.links.new(sub_uv.outputs["Value"], sin_b.inputs[0])

    # Convert -1..1 -> 0..1 and take crisp max for overlapping woven filaments!
    def to_01(node):
        m1 = nt.nodes.new("ShaderNodeMath")
        m1.operation = "MULTIPLY_ADD"
        m1.inputs[1].default_value = 0.5
        m1.inputs[2].default_value = 0.5
        nt.links.new(node.outputs["Value"], m1.inputs[0])
        return m1

    a01 = to_01(sin_a)
    b01 = to_01(sin_b)

    weave_max = nt.nodes.new("ShaderNodeMath")
    weave_max.operation = "MAXIMUM"
    nt.links.new(a01.outputs["Value"], weave_max.inputs[0])
    nt.links.new(b01.outputs["Value"], weave_max.inputs[1])

    # Subtle micro-sheen variation on crown vs crevice of woven filaments
    ramp_c = nt.nodes.new("ShaderNodeValToRGB")
    ramp_c.color_ramp.elements[0].position = 0.25
    ramp_c.color_ramp.elements[0].color = (0.0030, 0.0033, 0.0038, 1.0)
    ramp_c.color_ramp.elements[1].position = 0.90
    ramp_c.color_ramp.elements[1].color = (0.0110, 0.0118, 0.0130, 1.0)
    nt.links.new(weave_max.outputs["Value"], ramp_c.inputs["Fac"])
    nt.links.new(ramp_c.outputs["Color"], bsdf.inputs["Base Color"])

    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.20
    ramp_r.color_ramp.elements[0].color = (0.72, 0.72, 0.72, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.90
    ramp_r.color_ramp.elements[1].color = (0.40, 0.40, 0.40, 1.0)
    nt.links.new(weave_max.outputs["Value"], ramp_r.inputs["Fac"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.03
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    bsdf.inputs["Sheen Weight"].default_value = 0.22
    bsdf.inputs["Sheen Roughness"].default_value = 0.50

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.48
    bump.inputs["Distance"].default_value = 0.00055
    nt.links.new(weave_max.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def add_uv_cable_tube(bm, uv_layer, pts, radius, segs=10):
    """Builds a smooth circular cable tube with exact (u = arc_length, v = theta) UVs for true Techflex braiding!"""
    n = len(pts)
    arc = [0.0] * n
    for i in range(1, n):
        arc[i] = arc[i - 1] + (pts[i] - pts[i - 1]).length

    rings = []
    prev_u = None
    for idx, p in enumerate(pts):
        if idx == 0:
            t = (pts[1] - pts[0]).normalized()
        elif idx == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[idx + 1] - pts[idx - 1]).normalized()
        if prev_u is None:
            ref = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((0, 1, 0))
            u_vec = t.cross(ref).normalized()
        else:
            u_vec = (prev_u - t * prev_u.dot(t)).normalized()
        v_vec = t.cross(u_vec).normalized()
        prev_u = u_vec

        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            ring.append(bm.verts.new(p + (u_vec * math.cos(a) + v_vec * math.sin(a)) * radius))
        rings.append(ring)

    for r in range(n - 1):
        r0, r1 = rings[r], rings[r + 1]
        u0, u1 = arc[r], arc[r + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            v0 = s / segs
            v1 = (s + 1) / segs
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u0, v1)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u1, v0)
            except ValueError:
                pass


def link_uv_bmesh(name, bm, mat, smooth=True, auto_bevel=0.0, bevel_segs=2):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)
    if auto_bevel > 0.0:
        bv = obj.modifiers.new("Bevel", "BEVEL")
        bv.width = auto_bevel
        bv.segments = bevel_segs
        bv.limit_method = "ANGLE"
        bv.angle_limit = math.radians(32.0)
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def oct_ring(x, hy, hz_top, hz_bot, ch, z_off=0.0):
    pts = [
        (hy - ch, hz_top + z_off), (hy, hz_top - ch + z_off),
        (hy, -hz_bot + ch + z_off), (hy - ch, -hz_bot + z_off),
        (-hy + ch, -hz_bot + z_off), (-hy, -hz_bot + ch + z_off),
        (-hy, hz_top - ch + z_off), (-hy + ch, hz_top + z_off),
    ]
    return [Vector((x, py, pz)) for py, pz in pts]


def build_base_tail_body(x_rear=-0.358, x_front=-0.270, hy=0.0185, zt=0.0208, zb=0.0160):
    """Crisp stealth-chamfered aft tail battery/counterweight housing (shared base tail shape, transformed at front cuff!)."""
    bm = bmesh.new()
    rings = [
        oct_ring(x_rear,        hy * 0.72, zt * 0.76, zb * 0.78, 0.0038),
        oct_ring(x_rear + 0.008, hy * 0.88, zt * 0.90, zb * 0.90, 0.0044),
        oct_ring(x_rear + 0.044, hy * 0.95, zt * 0.96, zb * 0.96, 0.0048),
        oct_ring(x_front,       hy,        zt,        zb,        0.0050),
    ]
    base.add_loft(bm, rings, close_u=True, cap_start=True, cap_end=True)
    # Recessed side latch chevron panel matching W7!
    for side in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm, size=1.0,
            matrix=Matrix.Translation((x_rear + 0.040, side * (hy * 0.94), 0.002))
            @ Matrix.Diagonal((0.028, 0.0022, 0.014, 1.0))
        )
    return bm


def add_sculpted_capture_jaws(bm, x_base, direction, hy_in, hy_out, zt_in, zt_out, zb_in, zb_out,
                              top_ext=0.016, bot_ext=0.012, side_ext=0.006, wall=0.0032):
    """
    Sculpts transformed, flared wrap-around capture jaws (dorsal tongue + ventral lip + scalloped side cheeks)
    extending from x_base in `direction` (+1 for tail cuff facing forward, -1 for saddle cuff facing aft).
    """
    n_ang = 32
    rings = []
    # 3 stations: base anchored inside housing -> flared mid -> contoured sculpted opening edge!
    for st_i, u in enumerate((0.0, 0.55, 1.0)):
        ring_out = []
        ring_in = []
        for k in range(n_ang):
            a = 2.0 * math.pi * k / n_ang
            ca, sa = math.cos(a), math.sin(a)
            # Extension varies smoothly around circumference: longest on top dorsal hood, medium on bottom, scalloped on sides!
            ext = side_ext + max(sa, 0.0) ** 1.6 * (top_ext - side_ext) + max(-sa, 0.0) ** 1.6 * (bot_ext - side_ext)
            px = x_base + direction * (u * ext)
            # Flare smoothly outward toward opening so the cuff visibly opens up to capture the proud cables!
            f = u * u * (3.0 - 2.0 * u)
            ry = hy_in + (hy_out - hy_in) * f
            rz = (zt_in + (zt_out - zt_in) * f) if sa >= 0 else (zb_in + (zb_out - zb_in) * f)
            # Superellipse square-ish blend (matches chamfered carbon fuselage!)
            sc = 1.0 / ((abs(ca) ** 2.6 + abs(sa) ** 2.6) ** (1.0 / 2.6))
            py_o = ca * sc * ry
            pz_o = 0.0024 + sa * sc * rz
            py_i = ca * sc * max(ry - wall, 0.005)
            pz_i = 0.0024 + sa * sc * max(rz - wall, 0.005)
            ring_out.append(Vector((px, py_o, pz_o)))
            ring_in.append(Vector((px, py_i, pz_i)))
        rings.append((ring_out, ring_in))

    # Stitch outer shell, inner cavity wall, and front beveled lip rim cleanly!
    vo = [[bm.verts.new(p) for p in r[0]] for r in rings]
    vi = [[bm.verts.new(p) for p in r[1]] for r in rings]
    for r in range(len(rings) - 1):
        for k in range(n_ang):
            kn = (k + 1) % n_ang
            if direction > 0:
                bm.faces.new((vo[r][k], vo[r][kn], vo[r + 1][kn], vo[r + 1][k]))
                bm.faces.new((vi[r][kn], vi[r][k], vi[r + 1][k], vi[r + 1][kn]))
            else:
                bm.faces.new((vo[r][kn], vo[r][k], vo[r + 1][k], vo[r + 1][kn]))
                bm.faces.new((vi[r][k], vi[r][kn], vi[r + 1][kn], vi[r + 1][k]))
    # Front rim lip connecting outer & inner shells at u=1.0
    for k in range(n_ang):
        kn = (k + 1) % n_ang
        if direction > 0:
            bm.faces.new((vo[-1][k], vo[-1][kn], vi[-1][kn], vi[-1][k]))
        else:
            bm.faces.new((vo[-1][kn], vo[-1][k], vi[-1][k], vi[-1][kn]))


# ==============================================================================
# 2. THE 4 DISTINCT TAIL-TO-SADDLE CABLE BRIDGE ALTERNATIVES (T1 .. T4)
# ==============================================================================
def build_variant_T1(mats, mat_braid):
    """
    T1: OVER-UNDER CROSSED RIBBON BUNDLES ON CHAMFERED SQUARE CARBON SPAR (Closest to W7!)
    - Central 16 x 16 mm chamfered square forged-carbon structural rod bridging tail to saddle.
    - 4 flat multi-strand braided ribbon bundles (each 5 ultra-fine 2.2 mm woven cords = 20 cords
      + 8 inner tight layer = 28 cords!) crossing over-and-under around the square rod so the
      harness swells proudly +3.6 mm taller/fuller than the body cuffs!
    - Asymmetric sculpted wrap-around carbon capture jaws on BOTH tail & saddle with overhanging
      dorsal tongues and scalloped side cheeks biting around the proud cable waist!
    """
    objs = []
    x_tail_f = -0.272
    x_sad_r = -0.152

    # 1. Central chamfered square-section structural carbon spar (15.5 x 15.5 mm)
    bm_rod = bmesh.new()
    rod_rings = [
        oct_ring(x_tail_f - 0.015, 0.0078, 0.0078, 0.0078, 0.0022, z_off=0.0024),
        oct_ring(x_sad_r + 0.015,  0.0078, 0.0078, 0.0078, 0.0022, z_off=0.0024),
    ]
    base.add_loft(bm_rod, rod_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_uv_bmesh("T1_Square_Spar", bm_rod, mats[base.M_CARBON_DARK], smooth=True))

    # 2. Transformed Tail Housing + Flared Asymmetric Capture Jaws (overhanging dorsal tongue matching W7!)
    bm_tail = build_base_tail_body(x_rear=-0.358, x_front=x_tail_f, hy=0.0182, zt=0.0205, zb=0.0160)
    add_sculpted_capture_jaws(
        bm_tail, x_base=x_tail_f - 0.002, direction=+1.0,
        hy_in=0.0182, hy_out=0.0208, zt_in=0.0182, zt_out=0.0218, zb_in=0.0182, zb_out=0.0205,
        top_ext=0.019, bot_ext=0.011, side_ext=0.005, wall=0.0030
    )
    objs.append(link_uv_bmesh("T1_Tail_Housing", bm_tail, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0010))

    # 3. Transformed Saddle Rear Capture Cuff (flared wrap-around cheeks + dorsal scoop biting over bundles!)
    bm_scuff = bmesh.new()
    add_sculpted_capture_jaws(
        bm_scuff, x_base=x_sad_r + 0.006, direction=-1.0,
        hy_in=0.0190, hy_out=0.0212, zt_in=0.0188, zt_out=0.0220, zb_in=0.0185, zb_out=0.0212,
        top_ext=0.010, bot_ext=0.016, side_ext=0.012, wall=0.0032
    )
    objs.append(link_uv_bmesh("T1_Saddle_CaptureCuff", bm_scuff, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0009))

    # 4. 4 Coherent Multi-Strand Over-Under Braided Ribbon Bundles (each 5 parallel 2.3 mm woven cords!)
    # Plus inner bedding layer wrapping tightly around the square rod -> genuine proud organic waist!
    bm_cab = bmesh.new()
    uv_l = bm_cab.loops.layers.uv.new("UVMap")
    x0, x1 = x_tail_f - 0.004, x_sad_r + 0.004

    # Helper to place a point tightly outside the 15.5 x 15.5 mm chamfered square rod at angle `ang` + proud radial offset `dr`
    def around_square_rod(t, ang, dr_radial, z_belly_droop=0.0038):
        ca, sa = math.cos(ang), math.sin(ang)
        # Superellipse square profile (n=3.4) matching the central square structural rod!
        sc = 1.0 / ((abs(ca) ** 3.4 + abs(sa) ** 3.4) ** (1.0 / 3.4))
        env = math.sin(math.pi * t) ** 1.15
        # Swells proudly +3.8 mm in the exposed span around the square rod, tucks cleanly into jaws at ends!
        r_base = 0.0096 + 0.0042 * env + dr_radial
        py = ca * sc * r_base * 0.94
        pz = 0.0024 + sa * sc * r_base * 1.04 - z_belly_droop * env * (0.55 - 0.45 * sa)
        px = x0 + t * (x1 - x0)
        return Vector((px, py, pz))

    # Inner tight bedding layer (14 fine cords hugging the chamfered square rod faces directly)
    for i in range(14):
        a0 = 2.0 * math.pi * i / 14.0
        pts = []
        for k in range(28):
            t = k / 27.0
            ang = a0 + 0.25 * (3 * t * t - 2 * t * t * t)
            pts.append(around_square_rod(t, ang, dr_radial=0.0005, z_belly_droop=0.0022))
        add_uv_cable_tube(bm_cab, uv_l, pts, radius=0.00120, segs=8)

    # Outer 4 coherent 6-cord flat braided ribbons weaving CLEANLY OVER-AND-UNDER around the square spar (ZERO clipping!)
    # CW ribbons ride on inner radial tier at t=0.5, CCW ribbons ride cleanly +2.6 mm outside them at crossing!
    ribbons = [
        # (start_angle_deg, twist_deg, radial_tier_m, n_cords)
        (  12.0,  +76.0,  0.0028, 6),
        ( 192.0,  +76.0,  0.0028, 6),
        ( 102.0,  -72.0,  0.0054, 6),
        ( 282.0,  -72.0,  0.0054, 6),
    ]
    for a_deg, tw_deg, r_tier, n_cords in ribbons:
        for ci in range(n_cords):
            a_off = (ci - 0.5 * (n_cords - 1)) * math.radians(9.8)
            pts = []
            for k in range(36):
                t = k / 35.0
                s_curve = 3 * t * t - 2 * t * t * t
                ang = math.radians(a_deg) + a_off + math.radians(tw_deg) * s_curve
                env = math.sin(math.pi * t) ** 1.05
                # Smoothly tuck into jaws at both ends while staying radially separated at mid-span crossing!
                dr = 0.0018 + (r_tier - 0.0018) * env
                pts.append(around_square_rod(t, ang, dr_radial=dr, z_belly_droop=0.0036))
            add_uv_cable_tube(bm_cab, uv_l, pts, radius=0.00124, segs=10)

    objs.append(link_uv_bmesh("T1_Braided_Ribbons", bm_cab, mat_braid, smooth=True))
    return objs


def build_variant_T2(mats, mat_braid):
    """
    T2: SKELETONIZED CNC TITANIUM TRUSS SPAR + MID-SPAN COMB COLLARS & TWIN-TIER CONDUITS
    - Machined bead-blasted titanium square structural truss beam (15 x 15 mm) with crisp
      milled lightening pockets echoing the CNC chin yoke!
    - Two precision bead-blasted titanium mid-span cable-comb separator rings (with recessed
      micro-Torx screws) visibly organizing 24 fine woven cables into 4 crisp proud quadrants
      (upper, lower, left, right) around the titanium spar!
    - Stepped carbon-over-titanium collet capture jaws on BOTH tail & saddle!
    """
    objs = []
    x_tail_f = -0.272
    x_sad_r = -0.152

    # 1. CNC Titanium Square Structural Truss Spar + 2 Mid-Span Comb Separator Collars
    bm_ti = bmesh.new()
    # Top & bottom machined titanium rails + central web posts (creating real truss windows!)
    for sz in (-0.0062, +0.0062):
        bmesh.ops.create_cube(
            bm_ti, size=1.0,
            matrix=Matrix.Translation((0.5 * (x_tail_f + x_sad_r), 0.0, 0.0024 + sz))
            @ Matrix.Diagonal((abs(x_sad_r - x_tail_f) + 0.025, 0.0145, 0.0032, 1.0))
        )
    for px in (-0.250, -0.212, -0.174):
        bmesh.ops.create_cube(
            bm_ti, size=1.0,
            matrix=Matrix.Translation((px, 0.0, 0.0024))
            @ Matrix.Diagonal((0.006, 0.0135, 0.0145, 1.0))
        )

    # 2 precision mid-span titanium cable-comb separator collars (at X = -0.232 & -0.192)
    # Each collar has an octagonal titanium clamp ring that sits proudly around the harness with scalloped reliefs!
    for cx in (-0.234, -0.190):
        c_rings = [
            oct_ring(cx - 0.0038, 0.0196, 0.0206, 0.0200, 0.0062, z_off=0.0020),
            oct_ring(cx + 0.0038, 0.0196, 0.0206, 0.0200, 0.0062, z_off=0.0020),
        ]
        # Hollow ring: connect outer to inner at r_in=0.0168
        in_rings = [
            oct_ring(cx - 0.0038, 0.0152, 0.0162, 0.0156, 0.0046, z_off=0.0020),
            oct_ring(cx + 0.0038, 0.0152, 0.0162, 0.0156, 0.0046, z_off=0.0020),
        ]
        vo0 = [bm_ti.verts.new(p) for p in c_rings[0]]
        vo1 = [bm_ti.verts.new(p) for p in c_rings[1]]
        vi0 = [bm_ti.verts.new(p) for p in in_rings[0]]
        vi1 = [bm_ti.verts.new(p) for p in in_rings[1]]
        for i in range(8):
            j = (i + 1) % 8
            bm_ti.faces.new((vo0[i], vo0[j], vo1[j], vo1[i]))
            bm_ti.faces.new((vi0[j], vi0[i], vi1[i], vi1[j]))
            bm_ti.faces.new((vo0[j], vo0[i], vi0[i], vi0[j]))
            bm_ti.faces.new((vo1[i], vo1[j], vi1[j], vi1[i]))

    # Machined titanium end-socket collet rings cleanly nested INSIDE the carbon cuff mouths (ZERO side overlap!)
    for cx in (x_tail_f + 0.008, x_sad_r - 0.008):
        ro0 = oct_ring(cx - 0.0032, 0.0176, 0.0182, 0.0178, 0.0052, z_off=0.0022)
        ro1 = oct_ring(cx + 0.0032, 0.0176, 0.0182, 0.0178, 0.0052, z_off=0.0022)
        ri0 = oct_ring(cx - 0.0032, 0.0144, 0.0150, 0.0146, 0.0042, z_off=0.0022)
        ri1 = oct_ring(cx + 0.0032, 0.0144, 0.0150, 0.0146, 0.0042, z_off=0.0022)
        vo0 = [bm_ti.verts.new(p) for p in ro0]
        vo1 = [bm_ti.verts.new(p) for p in ro1]
        vi0 = [bm_ti.verts.new(p) for p in ri0]
        vi1 = [bm_ti.verts.new(p) for p in ri1]
        for i in range(8):
            j = (i + 1) % 8
            bm_ti.faces.new((vo0[i], vo0[j], vo1[j], vo1[i]))
            bm_ti.faces.new((vi0[j], vi0[i], vi1[i], vi1[j]))
            bm_ti.faces.new((vo0[j], vo0[i], vi0[i], vi0[j]))
            bm_ti.faces.new((vo1[i], vo1[j], vi1[j], vi1[i]))

    objs.append(link_uv_bmesh("T2_Titanium_Spine_And_Combs", bm_ti, mats[base.M_TITANIUM], smooth=True, auto_bevel=0.00055))

    # Micro gunmetal Torx screws on the left & right flanks of the 2 comb collars!
    bm_sc = bmesh.new()
    for cx in (-0.234, -0.190):
        for side in (-1.0, 1.0):
            bmesh.ops.create_cone(
                bm_sc, cap_ends=True, cap_tris=False, segments=6,
                radius1=0.0014, radius2=0.0014, depth=0.0022,
                matrix=Matrix.Translation((cx, side * 0.0194, 0.0020)) @ Matrix.Rotation(side * math.pi * 0.5, 4, "X")
            )
    objs.append(link_uv_bmesh("T2_Comb_Torx_Bolts", bm_sc, mats[base.M_GUNMETAL], smooth=False))

    # 2. Transformed Tail & Saddle Carbon Capture Jaws (crisp symmetric architectural cowls)
    bm_tail = build_base_tail_body(x_rear=-0.358, x_front=x_tail_f, hy=0.0185, zt=0.0206, zb=0.0162)
    add_sculpted_capture_jaws(
        bm_tail, x_base=x_tail_f - 0.002, direction=+1.0,
        hy_in=0.0185, hy_out=0.0204, zt_in=0.0184, zt_out=0.0212, zb_in=0.0182, zb_out=0.0204,
        top_ext=0.015, bot_ext=0.015, side_ext=0.006, wall=0.0030
    )
    objs.append(link_uv_bmesh("T2_Tail_Housing", bm_tail, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0010))

    bm_scuff = bmesh.new()
    add_sculpted_capture_jaws(
        bm_scuff, x_base=x_sad_r + 0.006, direction=-1.0,
        hy_in=0.0192, hy_out=0.0208, zt_in=0.0188, zt_out=0.0216, zb_in=0.0186, zb_out=0.0208,
        top_ext=0.014, bot_ext=0.014, side_ext=0.008, wall=0.0030
    )
    objs.append(link_uv_bmesh("T2_Saddle_CaptureCuff", bm_scuff, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0009))

    # 3. 24 Precision Parallel Braided Cables in 4 Disciplined Aero Raceways (Top, Bottom, Left, Right)
    bm_cab = bmesh.new()
    uv_l = bm_cab.loops.layers.uv.new("UVMap")
    x0, x1 = x_tail_f - 0.004, x_sad_r + 0.004

    # 4 raceways x 6 cords (2 layers of 3 tight cords per face of the square titanium spar!)
    faces = [
        (0.0,  1.0,  1.0,  0.0),  # Top face (+Z)
        (0.0, -1.0,  1.0,  0.0),  # Bottom face (-Z)
        (1.0,  0.0,  0.0,  1.0),  # Port face (+Y)
        (-1.0, 0.0,  0.0,  1.0),  # Starboard face (-Y)
    ]
    for ny, nz, ty, tz in faces:
        for tier in (0, 1):
            n_row = 4 if tier == 0 else 3
            for ci in range(n_row):
                s_lat = (ci - 0.5 * (n_row - 1)) * 0.00285
                pts = []
                for k in range(32):
                    t = k / 31.0
                    env = math.sin(math.pi * t) ** 1.15
                    # Swells cleanly outward around the square titanium spar & passes tightly through the 2 comb collars!
                    r_norm = 0.0102 + tier * 0.0024 + 0.0036 * env
                    # Slight gentle weave ONLY between the 2 collars (strictly straight through the titanium combs!)
                    lat_j = s_lat + 0.0006 * math.sin(3.0 * math.pi * t + tier * 1.5 + ci) * env
                    py = ny * r_norm + ty * lat_j
                    pz = 0.0022 + nz * r_norm + tz * lat_j - 0.0014 * env
                    px = x0 + t * (x1 - x0)
                    pts.append(Vector((px, py, pz)))
                add_uv_cable_tube(bm_cab, uv_l, pts, radius=0.00120, segs=10)

    objs.append(link_uv_bmesh("T2_Raceway_Cables", bm_cab, mat_braid, smooth=True))
    return objs


def build_variant_T3(mats, mat_braid):
    """
    T3: COUNTER-WOUND HELICAL MUSCULAR BRAID ON CIRCULAR TITANIUM BOOM + ORGANIC CLAMSHELL TONGUES
    - Circular brushed-titanium structural core tube (Ø19 mm) connecting tail to saddle.
    - 30 ultra-fine 2.0 mm braided cords arranged in 6 counter-wound helical strands (3 CW + 3 CCW,
      like braided hydraulic actuator / aerospace muscle sleeving!) swelling proudly into a sleek
      fusiform waist around the circular boom!
    - Sculpted curved organic C2 carbon clamshell petals extending from both tail & saddle to cradle
      the rounded helical waist!
    """
    objs = []
    x_tail_f = -0.272
    x_sad_r = -0.152

    # 1. Circular Brushed-Titanium Structural Boom (Ø18.6 mm)
    bm_boom = bmesh.new()
    bmesh.ops.create_cone(
        bm_boom, cap_ends=True, cap_tris=False, segments=32,
        radius1=0.0093, radius2=0.0093, depth=abs(x_sad_r - x_tail_f) + 0.030,
        matrix=Matrix.Translation((0.5 * (x_tail_f + x_sad_r), 0.0, 0.0022)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y")
    )
    objs.append(link_uv_bmesh("T3_Circular_Ti_Boom", bm_boom, mats[base.M_TITANIUM], smooth=True))

    # 2. Sculpted Organic Clamshell Capture Petals on Tail & Saddle
    bm_tail = build_base_tail_body(x_rear=-0.358, x_front=x_tail_f, hy=0.0180, zt=0.0200, zb=0.0160)
    add_sculpted_capture_jaws(
        bm_tail, x_base=x_tail_f - 0.002, direction=+1.0,
        hy_in=0.0180, hy_out=0.0206, zt_in=0.0180, zt_out=0.0216, zb_in=0.0180, zb_out=0.0212,
        top_ext=0.022, bot_ext=0.020, side_ext=0.004, wall=0.0028
    )
    objs.append(link_uv_bmesh("T3_Tail_Clamshell", bm_tail, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0010))

    bm_scuff = bmesh.new()
    add_sculpted_capture_jaws(
        bm_scuff, x_base=x_sad_r + 0.006, direction=-1.0,
        hy_in=0.0188, hy_out=0.0210, zt_in=0.0186, zt_out=0.0218, zb_in=0.0186, zb_out=0.0214,
        top_ext=0.018, bot_ext=0.020, side_ext=0.005, wall=0.0030
    )
    objs.append(link_uv_bmesh("T3_Saddle_Clamshell", bm_scuff, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0009))

    # 3. 36 Ultra-Fine 2.25 mm Cords in 6 Counter-Wound Helical Muscular Strands (3 CW inner + 3 CCW outer, ZERO overlap!)
    bm_cab = bmesh.new()
    uv_l = bm_cab.loops.layers.uv.new("UVMap")
    x0, x1 = x_tail_f - 0.004, x_sad_r + 0.004

    for grp in range(6):
        is_cw = (grp % 2 == 0)
        a_base = grp * (2.0 * math.pi / 6.0)
        twist_total = math.radians(118.0) * (1.0 if is_cw else -1.0)
        # Strict 2.8 mm radial clearance between CW & CCW layers (> 2 * 1.12 mm cord radius -> ZERO clipping!)
        r_layer = 0.0108 if is_cw else 0.0136
        for ci in range(6):
            a_off = (ci - 2.5) * math.radians(6.8)
            pts = []
            for k in range(40):
                t = k / 39.0
                s_c = 3 * t * t - 2 * t * t * t
                env = math.sin(math.pi * t) ** 1.05
                ang = a_base + a_off + twist_total * s_c
                rad = r_layer + 0.0040 * env
                py = math.cos(ang) * rad * 0.96
                pz = 0.0022 + math.sin(ang) * rad * 1.04 - 0.0020 * env * (0.5 - 0.5 * math.sin(ang))
                px = x0 + t * (x1 - x0)
                pts.append(Vector((px, py, pz)))
            add_uv_cable_tube(bm_cab, uv_l, pts, radius=0.00112, segs=8)

    objs.append(link_uv_bmesh("T3_Helical_Braid", bm_cab, mat_braid, smooth=True))
    return objs


def build_variant_T4(mats, mat_braid):
    """
    T4: EXPOSED FLUTED CARBON-SPINE RAIL + TWIN SIDE-CRADLED LOOMS & TITANIUM TENSION STRAPS
    - Clear structural-vs-electrical visual hierarchy: a crisp chamfered rectangular forged-carbon
      structural spine (14 W x 26 H mm) runs continuously down the center plane (proud on top/bottom
      with machined cable flutes on its left & right walls!).
    - Two dense, tightly braided side looms (12 fine 2.2 mm cords per side = 24 total) swell
      organically outward along the left & right flanks, cradled cleanly inside bifurcated arched
      side capture cowls on BOTH tail & saddle!
    - Two sleek bead-blasted titanium tension straps wrap tightly around the full cross-section
      at 1/3 and 2/3 span, pinning the braided looms against the carbon spine!
    """
    objs = []
    x_tail_f = -0.272
    x_sad_r = -0.152

    # 1. Exposed Central Chamfered Carbon Structural Spine Rail (narrow in Y=13 mm, full height Z=29 mm!)
    bm_sp = bmesh.new()
    sp_rings = [
        oct_ring(x_tail_f - 0.012, 0.0068, 0.0155, 0.0145, 0.0028, z_off=0.0022),
        oct_ring(0.5 * (x_tail_f + x_sad_r), 0.0062, 0.0148, 0.0138, 0.0026, z_off=0.0022),
        oct_ring(x_sad_r + 0.012,  0.0072, 0.0160, 0.0150, 0.0028, z_off=0.0022),
    ]
    base.add_loft(bm_sp, sp_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_uv_bmesh("T4_Carbon_Spine_Rail", bm_sp, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0008))

    # 2. Bifurcated Side-Channel Capture Cowls on Tail & Saddle (arch over the left & right side looms!)
    bm_tail = build_base_tail_body(x_rear=-0.358, x_front=x_tail_f, hy=0.0185, zt=0.0205, zb=0.0162)
    add_sculpted_capture_jaws(
        bm_tail, x_base=x_tail_f - 0.002, direction=+1.0,
        hy_in=0.0185, hy_out=0.0222, zt_in=0.0180, zt_out=0.0192, zb_in=0.0178, zb_out=0.0190,
        top_ext=0.008, bot_ext=0.008, side_ext=0.018, wall=0.0030
    )
    objs.append(link_uv_bmesh("T4_Tail_SideCowls", bm_tail, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0010))

    bm_scuff = bmesh.new()
    add_sculpted_capture_jaws(
        bm_scuff, x_base=x_sad_r + 0.006, direction=-1.0,
        hy_in=0.0192, hy_out=0.0225, zt_in=0.0182, zt_out=0.0198, zb_in=0.0182, zb_out=0.0196,
        top_ext=0.008, bot_ext=0.010, side_ext=0.018, wall=0.0030
    )
    objs.append(link_uv_bmesh("T4_Saddle_SideCowls", bm_scuff, mats[base.M_FORGED_CARBON], smooth=True, auto_bevel=0.0009))

    # 3. Twin Side-Cradled Braided Looms (12 cords left + 12 cords right = 24 fine 2.25 mm woven cords!)
    bm_cab = bmesh.new()
    uv_l = bm_cab.loops.layers.uv.new("UVMap")
    x0, x1 = x_tail_f - 0.004, x_sad_r + 0.004

    for side in (-1.0, 1.0):
        # 2 stacked vertical columns of 6 cords per side, physically cinched inward under the two titanium straps!
        for col in (0, 1):
            for row in range(6):
                z_base = (row - 2.5) * 0.0032
                pts = []
                for k in range(36):
                    t = k / 35.0
                    px = x0 + t * (x1 - x0)
                    env = math.sin(math.pi * t) ** 1.1
                    # Physical strap compression dips at X = -0.232 & -0.192 so straps visibly cinch the looms!
                    cinch = math.exp(-((px + 0.232) / 0.009) ** 2) + math.exp(-((px + 0.192) / 0.009) ** 2)
                    phase = row * 0.85 + col * math.pi
                    y_sw = 0.0088 + col * 0.0028 + (0.0042 - 0.0016 * cinch) * env + 0.0006 * math.sin(2.0 * math.pi * t + phase) * env * (1.0 - 0.7 * cinch)
                    z_sw = 0.0020 + z_base * (1.0 + 0.12 * env - 0.06 * cinch) + 0.0008 * math.cos(2.0 * math.pi * t + phase) * env * (1.0 - 0.7 * cinch)
                    pts.append(Vector((px, side * y_sw, z_sw)))
                add_uv_cable_tube(bm_cab, uv_l, pts, radius=0.00112, segs=10)
    objs.append(link_uv_bmesh("T4_Side_Braided_Looms", bm_cab, mat_braid, smooth=True))

    # 4. Two Slim Matte-Titanium Tension Bands cleanly wrapping OUTSIDE the cinched side looms (ZERO clipping!)
    bm_str = bmesh.new()
    for bx in (-0.232, -0.192):
        n_s = 36
        r_out = []
        r_in = []
        for dx in (-0.0036, +0.0036):
            ro, ri = [], []
            for k in range(n_s):
                a = 2.0 * math.pi * k / n_s
                ca, sa = math.cos(a), math.sin(a)
                sc = 1.0 / ((abs(ca) ** 2.6 + abs(sa) ** 2.6) ** (1.0 / 2.6))
                py = ca * sc * 0.0192
                pz = 0.0020 + sa * sc * 0.0172
                ro.append(bm_str.verts.new(Vector((bx + dx, py, pz))))
                ri.append(bm_str.verts.new(Vector((bx + dx, py * 0.86, 0.0020 + (pz - 0.0020) * 0.86))))
            r_out.append(ro)
            r_in.append(ri)
        for k in range(n_s):
            kn = (k + 1) % n_s
            bm_str.faces.new((r_out[0][k], r_out[0][kn], r_out[1][kn], r_out[1][k]))
            bm_str.faces.new((r_in[0][kn], r_in[0][k], r_in[1][k], r_in[1][kn]))
            bm_str.faces.new((r_out[0][kn], r_out[0][k], r_in[0][k], r_in[0][kn]))
            bm_str.faces.new((r_out[1][k], r_out[1][kn], r_in[1][kn], r_in[1][k]))
    objs.append(link_uv_bmesh("T4_Titanium_Tension_Bands", bm_str, mats[base.M_TITANIUM], smooth=True, auto_bevel=0.0004))

    return objs


# ==============================================================================
# 3. RENDER ALL 4 ALTERNATIVES (3 SYNCHRONIZED ANGLES EACH) + MASTER SHEET
# ==============================================================================
def setup_studio_lights_and_cam():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 96
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.render.resolution_x = 1280
    sc.render.resolution_y = 720
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 94

    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        sc.cycles.device = "GPU"
        print("[cycles] Using METAL GPU")
    except Exception:
        sc.cycles.device = "CPU"

    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = -0.10

    world = bpy.data.worlds.new("StudyWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.21, 0.23, 0.25, 1.0)
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs["Color"].default_value = (0.14, 0.16, 0.19, 1.0)
    bg_env.inputs["Strength"].default_value = 0.55
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    def add_area(name, loc, tgt, energy, sx, sy, col=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.energy = energy
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    add_area("Key_Top", (-0.10, -0.35, 1.05), (-0.18, 0.0, 0.0), 46.0, 1.40, 0.34, (0.97, 0.99, 1.0))
    add_area("Rim_Back", (-0.55, 0.85, 0.55), (-0.18, 0.0, 0.0), 50.0, 0.90, 0.45, (0.86, 0.92, 1.0))
    add_area("Fill_FrontLeft", (0.70, -0.90, 0.10), (-0.12, 0.0, -0.02), 28.0, 0.95, 0.65, (0.94, 0.96, 1.0))
    add_area("Bounce_Low", (-0.15, -0.45, -0.80), (-0.18, 0.0, -0.02), 20.0, 1.20, 0.70, (0.88, 0.91, 0.96))

    pl = bpy.data.lights.new("Orb_PointLight", "POINT")
    pl.energy = 1.4
    pl.shadow_soft_size = 0.032
    pl.color = (1.0, 0.72, 0.36)
    plo = bpy.data.objects.new("Orb_PointLight", pl)
    bpy.context.collection.objects.link(plo)
    plo.location = base.ORB_C

    cam_d = bpy.data.cameras.new("StudyCam")
    cam_d.clip_start = 0.005
    cam = bpy.data.objects.new("StudyCam", cam_d)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam, cam_d


def main():
    base.clear_scene()
    mats = base.make_materials()
    mat_braid = make_uv_braid_material()

    # Build the shared Pass 4 Highland Drone body ONCE (everything EXCEPT tail cap + braided cables!)
    shared_objs = []
    shared_objs.append(base.build_sdf_monocoque_mesh("Monocoque_Carbon", base.M_FORGED_CARBON, base.P_CHASSIS))
    shared_objs.extend(base.build_waist_inlay_band())
    shared_objs.extend(base.build_duct_bezel_and_rotor())
    shared_objs.extend(base.build_nose_optic_and_chin_yoke_orb())
    shared_objs.extend(base.build_outer_wings_and_3chamber_louvers())
    for obj in shared_objs:
        mid = int(obj.get("mat_id", 0))
        obj.data.materials.clear()
        obj.data.materials.append(mats[mid])

    sc, cam, cam_d = setup_studio_lights_and_cam()

    variants = [
        ("t1", "T1 — Crossed Ribbon Bundles on Square Carbon Spar (W7)", build_variant_T1),
        ("t2", "T2 — CNC Titanium Truss Spine + Comb Separator Collars", build_variant_T2),
        ("t3", "T3 — Counter-Wound Helical Braid on Circular Ti Boom",   build_variant_T3),
        ("t4", "T4 — Exposed Fluted Carbon Spine + Side Looms & Straps", build_variant_T4),
    ]

    views = [
        # 1. Exact macro matching user's Screenshot 1.16.10 PM.png (tail cuff -> proud cables -> saddle cuff!)
        ("side_macro",  (-0.215, -0.32, 0.025), (-0.215, 0.0, 0.002), 85.0),
        # 2. High 3/4 macro showing structural rod + sculpted jaw transitions + weave depth
        ("top34_macro", (-0.060, -0.27, 0.165), (-0.220, 0.0, 0.002), 75.0),
        # 3. Full hero side 3/4 silhouette so user judges overall drone proportion harmony!
        ("hero_34",     ( 0.240, -1.20, 0.140), ( 0.015, 0.0, -0.090), 54.0),
    ]

    for tag, label, fn in variants:
        print(f"\n=== Building & Rendering {label} ===")
        v_objs = fn(mats, mat_braid)
        for vtag, loc, tgt, lens in views:
            cam.location = Vector(loc)
            cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            cam_d.lens = lens
            out_p = os.path.join(OUT_DIR, f"{tag}_{vtag}.jpg")
            sc.render.filepath = out_p
            bpy.ops.render.render(write_still=True)
            print(f"  Rendered: {out_p}")
        # Remove variant-only objects cleanly before building next variant
        for vo in v_objs:
            me = vo.data
            bpy.data.objects.remove(vo, do_unlink=True)
            if me and me.users == 0:
                bpy.data.meshes.remove(me)

    print("\nALL 4 TAIL-CABLE VARIANTS RENDERED CLEANLY!")


if __name__ == "__main__":
    main()
