from pathlib import Path
#!/usr/bin/env python3
"""
Scene 03 — Highland Orb-Recon Drone (W7 + D6/D2 Hybrid) — Industrial-Grade Blender 5.2 Builder
===============================================================================================
Faithfully models the user's picked Highland Orb-Recon Drone (W7) with the user-locked
horizontal circular through-body lift-fan duct (D6 airflow direction + D2 surface grace &
Torx-bolted titanium bezel), ZERO shortcuts and ZERO sausage primitives:

Architecture:
  1. MONOLITHIC AUTOCLAVE FORGED-CARBON MONOCOQUE via Native OpenVDB 3D Analytical SDF
     (0.85 mm voxel precision -> adaptive quad-dominant OpenVDB convertToPolygons):
       - Center saddle with taut flat-crowned dorsal spine, swept ventral keel, exact
         sculpted triangular through-window with flared C2 concave bevel lips, recessed
         internal diagonal stiffener rib, and recessed rear cable socket cuff.
       - Seamless downward-splayed monolithic wing root necks (zero folding hinges!).
       - Sleek stealth-faceted W7 nose pod (taut 46 mm height, crisp diagonal shoulder
         chine) smoothly C2-faired into the horizontal circular lift-fan shroud
         (R_bore = 44 mm, R_outer = 55 mm), with 100% mathematically exact vertical bore
         & flush machined bezel seat subtractions (ZERO geometry ever poking into bore!).
  2. PRECISION HARD-SURFACE CAD MECHANICAL JEWELRY:
       - Flush 2.5 mm bead-blasted titanium waist inlay ring + lower micro-bolt dimple.
       - Recessed machined titanium intake & exhaust bellmouth bezel rings with 8 genuine
         counterbored Torx micro-socket bolts.
       - Articulated 5-blade twisted dark-carbon airfoil lift rotor + conical CNC spinner +
         wound copper-gold electromagnetic stator + 3 slim lower stator struts + subtle
         3-blade counter-rotating lower exhaust stage.
       - Tapered titanium nose optic collar + PURE GLOSSY JET-BLACK OPTICAL SPHERE
         (zero blue tint).
       - Twin flat-sided CNC-milled skeletonized titanium chin yoke arms with machined
         triangular lightening pockets + slim 12.5 mm meridian titanium C-band orb collar
         (NO bulky dome helmet!) + warm 3200K glowing frosted-glass orb (85%+ exposed).
       - 26 fine 3.1 mm braided techflex rear umbilical cables arranged in a disciplined,
         taut two-layer woven harness around a dark carbon spine core, terminating cleanly
         inside a crisp stealth-chamfered aft tail cap with recessed chevron latch detail.
       - Monolithic outer faceted stealth wing blades with bold 3-chamber underside
         architectural carbon louver pods.

Outputs:
  - scenes/03-forest-house/terrain/hero_assets/scene03_highland_drone.hmesh
  - scenes/03-forest-house/terrain/hero_assets/scene03_highland_drone_rig.json
  - scenes/03-forest-house/assets/blender/scene03_highland_drone.blend
  - 5 studio Cycles renders + 2x2 contact sheet in
    scenes/03-forest-house/assets/highland_drone/renders/
"""

import os
import sys
import math
import json
import time
import struct
import numpy as np
import bpy
import bmesh
import openvdb
from mathutils import Vector, Matrix, Euler

ROOT = str(Path(__file__).resolve().parents[1])
OUT_ASSETS = os.path.join(ROOT, "scenes/03-forest-house/terrain/hero_assets")
OUT_BLEND = os.path.join(ROOT, "scenes/03-forest-house/assets/blender/scene03_highland_drone.blend")
OUT_RENDERS = os.path.join(ROOT, "scenes/03-forest-house/assets/highland_drone/renders")
os.makedirs(OUT_ASSETS, exist_ok=True)
os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
os.makedirs(OUT_RENDERS, exist_ok=True)

# Articulated Part IDs (packed in HMESH vertex attribute `part_id`)
P_CHASSIS = 0      # Monocoque + wings + louver pods + cables + tail + bezels + stator + chin yoke
P_ROTOR_TOP = 1    # Upper 5-blade dark-carbon rotor + conical CNC spinner
P_ROTOR_BOT = 2    # Lower counter-rotating 3-blade exhaust rotor
P_OPTIC = 3        # Pure glossy jet-black nose optical sphere
P_ORB_GIMBAL = 4   # Slim titanium meridian C-band + warm 3200K frosted orb

# Material IDs (packed in HMESH vertex attribute `mat_id`)
M_FORGED_CARBON = 0
M_CARBON_DARK = 1     # Louver cavities, inner bore liner, dark blade carbon
M_TITANIUM = 2        # Bead-blasted aerospace titanium (bezels, yoke, C-band, seam ring)
M_GUNMETAL = 3        # CNC dark gunmetal (spinner, Torx sockets, optic bezel inner lip)
M_BRAID_CABLE = 4     # Fine matte-black techflex braided umbilical sleeves
M_BLACK_OPTIC = 5     # Pure glossy jet-black optical sensor sphere (zero blue tint!)
M_COPPER_COIL = 6     # Wound copper-gold brushless motor stator windings
M_ORB_GLOW = 7        # Warm 3200K glowing frosted borosilicate orb

# Master Key Coordinates (meters, +X forward, +Y port/left, +Z up)
X_DUCT = 0.165
R_BORE = 0.0440          # 88 mm taut circular duct bore
R_BEZEL_OUT = 0.0504     # 100.8 mm titanium bezel outer OD
R_SHROUD_OUT = 0.0565    # 113 mm sleek forged-carbon outer shroud OD
Z_DUCT_TOP = 0.0216      # Flush with sloped dorsal nose deck (ZERO raised bump!)
Z_DUCT_BOT = -0.0206     # Flush with ventral nose deck (slim 42.2 mm duct thickness!)

OPTIC_C = Vector((0.338, 0.0, 0.0005))
OPTIC_R = 0.0138

ORB_PIVOT = Vector((0.326, 0.0, -0.071))
ORB_C = Vector((0.326, 0.0, -0.071))
ORB_R = 0.0345

# Wing axis vectors (left +Y, mirrored for right -Y)
WING_ORIGIN_L = Vector((-0.084, 0.014, -0.031))
WING_DIR_L = Vector((-0.24, 0.77, -0.59)).normalized()
# Chord direction in wing plane (pointing forward-ish & slightly up perpendicular to span)
_w_tmp = Vector((1.0, 0.0, 0.0))
WING_CHORD_L = (_w_tmp - WING_DIR_L * _w_tmp.dot(WING_DIR_L)).normalized()
WING_NORM_L = WING_DIR_L.cross(WING_CHORD_L).normalized()
if WING_NORM_L.z < 0:
    WING_NORM_L = -WING_NORM_L


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ==============================================================================
# 1. CYCLES STUDIO MATERIALS (Deep Matte-Satin Forged Carbon, NOT Light Grey!)
# ==============================================================================
def make_materials():
    mats = {}

    def new_mat(name):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return m, nt, bsdf, out

    # 0. Forged Carbon Composite — TRUE DEEP STEALTH MATTE-SATIN JET BLACK (matching W7 & D6/D2!)
    m, nt, bsdf, _ = new_mat("Mat_ForgedCarbon")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

    # Fine chopped carbon tow flakes (high frequency, subtle dark satin shimmer — ZERO camo patchiness!)
    vor1 = nt.nodes.new("ShaderNodeTexVoronoi")
    vor1.feature = "F1"
    vor1.inputs["Scale"].default_value = 310.0
    vor1.inputs["Randomness"].default_value = 0.92
    nt.links.new(mp.outputs["Vector"], vor1.inputs["Vector"])

    vor2 = nt.nodes.new("ShaderNodeTexVoronoi")
    vor2.feature = "F1"
    vor2.inputs["Scale"].default_value = 145.0
    vor2.inputs["Randomness"].default_value = 0.88
    nt.links.new(mp.outputs["Vector"], vor2.inputs["Vector"])

    # Convert Voronoi RGB to scalar luminance cleanly before mixing
    rgb2bw1 = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(vor1.outputs["Color"], rgb2bw1.inputs["Color"])
    rgb2bw2 = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(vor2.outputs["Color"], rgb2bw2.inputs["Color"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 420.0
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])

    mix_v = nt.nodes.new("ShaderNodeMix")
    mix_v.data_type = "FLOAT"
    mix_v.inputs["Factor"].default_value = 0.45
    nt.links.new(rgb2bw1.outputs["Val"], mix_v.inputs["A"])
    nt.links.new(rgb2bw2.outputs["Val"], mix_v.inputs["B"])

    # Ultra-deep stealth obsidian-black forged carbon linear albedo: 0.0018 -> 0.0048 (pure black, subtle flake whisper!)
    ramp_c = nt.nodes.new("ShaderNodeValToRGB")
    ramp_c.color_ramp.elements[0].position = 0.15
    ramp_c.color_ramp.elements[0].color = (0.0018, 0.0020, 0.0023, 1.0)
    ramp_c.color_ramp.elements[1].position = 0.88
    ramp_c.color_ramp.elements[1].color = (0.0046, 0.0050, 0.0056, 1.0)
    nt.links.new(mix_v.outputs["Result"], ramp_c.inputs["Fac"])
    nt.links.new(ramp_c.outputs["Color"], bsdf.inputs["Base Color"])

    # Matte-satin flake roughness (0.38 -> 0.58) so black stays rich & deep without silver specular wash!
    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.15
    ramp_r.color_ramp.elements[0].color = (0.38, 0.38, 0.38, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.85
    ramp_r.color_ramp.elements[1].color = (0.58, 0.58, 0.58, 1.0)
    nt.links.new(mix_v.outputs["Result"], ramp_r.inputs["Fac"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.01
    bsdf.inputs["Specular IOR Level"].default_value = 0.24
    bsdf.inputs["Coat Weight"].default_value = 0.04
    bsdf.inputs["Coat Roughness"].default_value = 0.26

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.00035
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mats[M_FORGED_CARBON] = m

    # 1. Dark Matte Carbon (inner duct liner, louver pods, rotor blades)
    m, nt, bsdf, _ = new_mat("Mat_CarbonDark")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 320.0
    n2.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    bsdf.inputs["Base Color"].default_value = (0.0022, 0.0024, 0.0028, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.02
    bsdf.inputs["Roughness"].default_value = 0.46
    bsdf.inputs["Specular IOR Level"].default_value = 0.26
    b2 = nt.nodes.new("ShaderNodeBump")
    b2.inputs["Strength"].default_value = 0.03
    b2.inputs["Distance"].default_value = 0.00025
    nt.links.new(n2.outputs["Fac"], b2.inputs["Height"])
    nt.links.new(b2.outputs["Normal"], bsdf.inputs["Normal"])
    mats[M_CARBON_DARK] = m

    # 2. Bead-Blasted Warm Dark Aerospace Titanium (Grade-5 Ti-6Al-4V — matches W7 yoke & D2 bezel!)
    m, nt, bsdf, _ = new_mat("Mat_Titanium")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nt_ti = nt.nodes.new("ShaderNodeTexNoise")
    nt_ti.inputs["Scale"].default_value = 480.0
    nt_ti.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], nt_ti.inputs["Vector"])
    bsdf.inputs["Base Color"].default_value = (0.21, 0.198, 0.184, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.88
    bsdf.inputs["Roughness"].default_value = 0.36
    b_ti = nt.nodes.new("ShaderNodeBump")
    b_ti.inputs["Strength"].default_value = 0.035
    b_ti.inputs["Distance"].default_value = 0.0002
    nt.links.new(nt_ti.outputs["Fac"], b_ti.inputs["Height"])
    nt.links.new(b_ti.outputs["Normal"], bsdf.inputs["Normal"])
    mats[M_TITANIUM] = m

    # 3. Dark CNC Anodized Gunmetal (spinner, Torx socket wells, optic inner retainer)
    m, nt, bsdf, _ = new_mat("Mat_Gunmetal")
    bsdf.inputs["Base Color"].default_value = (0.025, 0.026, 0.029, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.86
    bsdf.inputs["Roughness"].default_value = 0.28
    mats[M_GUNMETAL] = m

    # 4. Photorealistic UV-Mapped 45°/-45° Diamond Techflex Braided Umbilical Sleeves!
    m, nt, bsdf, _ = new_mat("Mat_BraidCable")
    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    mul_u = nt.nodes.new("ShaderNodeMath")
    mul_u.operation = "MULTIPLY"
    mul_u.inputs[1].default_value = 2.0 * math.pi * 420.0
    nt.links.new(sep.outputs["X"], mul_u.inputs[0])

    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = "MULTIPLY"
    mul_v.inputs[1].default_value = 2.0 * math.pi * 7.0
    nt.links.new(sep.outputs["Y"], mul_v.inputs[0])

    add_uv = nt.nodes.new("ShaderNodeMath")
    add_uv.operation = "ADD"
    nt.links.new(mul_u.outputs["Value"], add_uv.inputs[0])
    nt.links.new(mul_v.outputs["Value"], add_uv.inputs[1])
    sin_a = nt.nodes.new("ShaderNodeMath")
    sin_a.operation = "SINE"
    nt.links.new(add_uv.outputs["Value"], sin_a.inputs[0])

    sub_uv = nt.nodes.new("ShaderNodeMath")
    sub_uv.operation = "SUBTRACT"
    nt.links.new(mul_u.outputs["Value"], sub_uv.inputs[0])
    nt.links.new(mul_v.outputs["Value"], sub_uv.inputs[1])
    sin_b = nt.nodes.new("ShaderNodeMath")
    sin_b.operation = "SINE"
    nt.links.new(sub_uv.outputs["Value"], sin_b.inputs[0])

    a01 = nt.nodes.new("ShaderNodeMath")
    a01.operation = "MULTIPLY_ADD"
    a01.inputs[1].default_value = 0.5
    a01.inputs[2].default_value = 0.5
    nt.links.new(sin_a.outputs["Value"], a01.inputs[0])

    b01 = nt.nodes.new("ShaderNodeMath")
    b01.operation = "MULTIPLY_ADD"
    b01.inputs[1].default_value = 0.5
    b01.inputs[2].default_value = 0.5
    nt.links.new(sin_b.outputs["Value"], b01.inputs[0])

    weave_max = nt.nodes.new("ShaderNodeMath")
    weave_max.operation = "MAXIMUM"
    nt.links.new(a01.outputs["Value"], weave_max.inputs[0])
    nt.links.new(b01.outputs["Value"], weave_max.inputs[1])

    ramp_c = nt.nodes.new("ShaderNodeValToRGB")
    ramp_c.color_ramp.elements[0].position = 0.25
    ramp_c.color_ramp.elements[0].color = (0.0014, 0.0015, 0.0018, 1.0)
    ramp_c.color_ramp.elements[1].position = 0.90
    ramp_c.color_ramp.elements[1].color = (0.0052, 0.0056, 0.0062, 1.0)
    nt.links.new(weave_max.outputs["Value"], ramp_c.inputs["Fac"])
    nt.links.new(ramp_c.outputs["Color"], bsdf.inputs["Base Color"])

    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.20
    ramp_r.color_ramp.elements[0].color = (0.76, 0.76, 0.76, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.90
    ramp_r.color_ramp.elements[1].color = (0.46, 0.46, 0.46, 1.0)
    nt.links.new(weave_max.outputs["Value"], ramp_r.inputs["Fac"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.01
    bsdf.inputs["Specular IOR Level"].default_value = 0.28
    bsdf.inputs["Sheen Weight"].default_value = 0.22
    bsdf.inputs["Sheen Roughness"].default_value = 0.50
    b_cb = nt.nodes.new("ShaderNodeBump")
    b_cb.inputs["Strength"].default_value = 0.48
    b_cb.inputs["Distance"].default_value = 0.00055
    nt.links.new(weave_max.outputs["Value"], b_cb.inputs["Height"])
    nt.links.new(b_cb.outputs["Normal"], bsdf.inputs["Normal"])
    mats[M_BRAID_CABLE] = m

    # 5. Pure Glossy Jet-Black Optical Sensor Sphere (ZERO BLUE TINT!)
    m, nt, bsdf, _ = new_mat("Mat_BlackOptic")
    bsdf.inputs["Base Color"].default_value = (0.0025, 0.0025, 0.0025, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.010
    bsdf.inputs["IOR"].default_value = 1.62
    bsdf.inputs["Specular IOR Level"].default_value = 0.85
    bsdf.inputs["Coat Weight"].default_value = 1.0
    bsdf.inputs["Coat Roughness"].default_value = 0.008
    mats[M_BLACK_OPTIC] = m

    # 6. Copper-Gold Brushless Stator Windings
    m, nt, bsdf, _ = new_mat("Mat_CopperCoil")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.34, 0.13, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.96
    bsdf.inputs["Roughness"].default_value = 0.24
    mats[M_COPPER_COIL] = m

    # 7. Warm 3200K Glowing Frosted Borosilicate Orb Lantern
    m, nt, bsdf, _ = new_mat("Mat_OrbGlow")
    bsdf.inputs["Base Color"].default_value = (1.0, 0.86, 0.64, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Emission Color"].default_value = (1.0, 0.72, 0.36, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 8.5
    mats[M_ORB_GLOW] = m

    return mats


# ==============================================================================
# 2. ANALYTICAL 3D SDF MONOCOQUE -> OPENVDB HIGH-PRECISION QUAD MESH
# ==============================================================================
def smin_poly(a, b, k):
    """C2 smooth polynomial union (autoclave-molded carbon fillet!)."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def smax_poly(a, b, k):
    """C2 smooth polynomial intersection/subtraction."""
    return -smin_poly(-a, -b, k)


def smoothstep_np(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sd_oct_section(y, z, hy, hz, ch, rad):
    """2D chamfered-rectangle (stealth faceted octagon) signed distance in (Y, Z)."""
    ay = np.abs(y)
    az = np.abs(z)
    # Box distance
    qy = ay - (hy - rad)
    qz = az - (hz - rad)
    d_box = np.sqrt(np.maximum(qy, 0.0) ** 2 + np.maximum(qz, 0.0) ** 2) + np.minimum(np.maximum(qy, qz), 0.0) - rad
    # 45-deg chamfer planes at corners
    d_ch = (ay + az - (hy + hz - ch)) * 0.70710678
    return smax_poly(d_box, d_ch, rad * 0.75)


def sd_triangle_2d(px, pz, a, b, c):
    """Exact 2D signed distance to triangle (a, b, c) in (X, Z)."""
    def seg_d2(p0x, p0z, ax, az, bx, bz):
        ex, ez = bx - ax, bz - az
        wx, wz = p0x - ax, p0z - az
        t = np.clip((wx * ex + wz * ez) / (ex * ex + ez * ez + 1e-12), 0.0, 1.0)
        dx, dz = wx - ex * t, wz - ez * t
        return dx * dx + dz * dz, ex * wz - ez * wx

    d0, s0 = seg_d2(px, pz, a[0], a[1], b[0], b[1])
    d1, s1 = seg_d2(px, pz, b[0], b[1], c[0], c[1])
    d2, s2 = seg_d2(px, pz, c[0], c[1], a[0], a[1])
    d = np.sqrt(np.minimum(np.minimum(d0, d1), d2))
    # Inside test (works for either winding if we check sign consistency)
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    sgn = 1.0 if area >= 0 else -1.0
    inside = (s0 * sgn >= 0) & (s1 * sgn >= 0) & (s2 * sgn >= 0)
    return np.where(inside, -d, d)


def sd_capsule_3d(x, y, z, a, b, r):
    ab = b - a
    apx, apy, apz = x - a[0], y - a[1], z - a[2]
    t = np.clip((apx * ab[0] + apy * ab[1] + apz * ab[2]) / (np.dot(ab, ab) + 1e-12), 0.0, 1.0)
    dx = apx - ab[0] * t
    dy = apy - ab[1] * t
    dz = apz - ab[2] * t
    return np.sqrt(dx * dx + dy * dy + dz * dz) - r


def eval_monocoque_sdf_slice(x, y, z):
    """
    Evaluate exact 3D Signed Distance Field of the ENTIRE monolithic forged-carbon
    W7 + D6/D2 monocoque (Center Hollow Saddle + Monolithic Wing Root Necks +
    Sleek Stealth-Faceted Nose Pod + Horizontal Circular Ducted Lift-Fan Shroud).
    All lengths in meters. Negative = inside carbon solid.
    """
    # ------------------------------------------------------------------
    # PART A: CENTER SADDLE MONOCOQUE (X in [-0.156, +0.036])
    # ------------------------------------------------------------------
    # Piece-wise smooth longitudinal profiles matching w7_2_saddle_wings.png:
    # Dorsal ridge: cuff (+0.020) -> crisp rear ridge crest (+0.031 @ -0.128) -> taut slope (+0.024 @ +0.030)
    t_crest = smoothstep_np(-0.152, -0.126, x)
    t_slope = smoothstep_np(-0.126, 0.030, x)
    z_top_s = 0.0205 + 0.0105 * t_crest * (1.0 - 0.55 * t_slope) - 0.0020 * t_slope

    # Ventral keel: cuff (-0.0155) -> swept structural keel (-0.045 @ -0.080) -> waist (-0.0225 @ +0.030)
    keel_bump = np.exp(-((x + 0.080) / 0.044) ** 2)
    z_bot_s = -0.0155 - 0.0070 * smoothstep_np(-0.145, 0.028, x) - 0.0255 * keel_bump

    # Half-width: cuff (18.5 mm) -> saddle structural wall (23.5 mm) -> waist (21.5 mm)
    w_s = 0.0185 + 0.0052 * np.exp(-((x + 0.075) / 0.068) ** 2) + 0.0030 * smoothstep_np(-0.130, 0.028, x)

    zc_s = 0.5 * (z_top_s + z_bot_s)
    hz_s = np.maximum(0.5 * (z_top_s - z_bot_s), 0.008)
    d_sad_sec = sd_oct_section(y, z - zc_s, w_s, hz_s, ch=0.0085, rad=0.0032)
    # Longitudinal bounds of saddle (clean square-chamfered rear cuff at X=-0.155, blends into nose at X=+0.032)
    d_sad_x = np.maximum(-0.155 - x, x - 0.036)
    d_saddle = smax_poly(d_sad_sec, d_sad_x, 0.0030)

    # Subtract recessed rear cable socket cavity (X < -0.142) -> 3.5 mm crisp carbon cuff wall!
    d_cab_cav_yz = sd_oct_section(y, z - 0.0025, 0.0142, 0.0138, ch=0.005, rad=0.003)
    d_cab_cav = np.maximum(d_cab_cav_yz, x - (-0.141))
    d_saddle = smax_poly(d_saddle, -d_cab_cav, 0.0018)

    # ------------------------------------------------------------------
    # PART B: ICONIC W7 HOLLOW TRIANGULAR THROUGH-WINDOW + RECESSED RIB
    # ------------------------------------------------------------------
    # Exact rounded aerodynamic triangle in (X, Z), flared outward along |Y| for C2 autoclave bevel!
    # Rear-top (-0.104, +0.015), rear-bot (-0.088, -0.019), forward apex (-0.016, +0.004)
    d_tri_2d = sd_triangle_2d(
        x, z,
        a=(-0.103, 0.0145),
        b=(-0.085, -0.0185),
        c=(-0.016, 0.0045),
    )
    # Round corners by 6.5 mm (positive shrink then negative expand = crisp filleted triangle)
    # Flared bellmouth opening toward outer |Y| flanks (exactly like w7_2_saddle_wings.png!)
    y_flare = 0.0038 * smoothstep_np(0.008, 0.025, np.abs(y))
    d_window = d_tri_2d - (0.0042 + y_flare)
    d_saddle = smax_poly(d_saddle, -d_window, 0.0048)

    # Subtle recessed internal diagonal carbon stiffener rib strictly inside the center of the cutout (|Y| < 5.2 mm)
    # Bridges SOLIDLY from lower-rear inner wall all the way into forward-upper inner wall (ZERO floating tip!)
    rib_a = np.array([-0.092, 0.0, -0.018], dtype=np.float32)
    rib_b = np.array([-0.018, 0.0,  0.007], dtype=np.float32)
    d_rib = sd_capsule_3d(x, y * 1.25, z, rib_a, rib_b, 0.0038)
    # Keep rib cleanly recessed inside saddle outer hull
    d_rib = np.maximum(d_rib, d_sad_sec + 0.0060)
    d_saddle = smin_poly(d_saddle, d_rib, 0.0045)

    # ------------------------------------------------------------------
    # PART C: MONOLITHIC SWEPT WING ROOT NECKS (Both ±Y, Zero Hinges!)
    # ------------------------------------------------------------------
    # Mirror symmetry across Y=0 so both left & right wing roots are 100% identical!
    ay = np.abs(y)
    # Project (x, ay, z) onto left wing frame (origin = WING_ORIGIN_L, span = WING_DIR_L, chord = WING_CHORD_L, norm = WING_NORM_L)
    rx = x - WING_ORIGIN_L.x
    ry = ay - WING_ORIGIN_L.y
    rz = z - WING_ORIGIN_L.z
    s_w = rx * WING_DIR_L.x + ry * WING_DIR_L.y + rz * WING_DIR_L.z
    c_w = rx * WING_CHORD_L.x + ry * WING_CHORD_L.y + rz * WING_CHORD_L.z
    n_w = rx * WING_NORM_L.x + ry * WING_NORM_L.y + rz * WING_NORM_L.z

    # Wing neck tapers smoothly from broad root (chord 32 mm at s=0) -> predatory narrow neck (17.5 mm at s=0.05..0.115)
    t_root = smoothstep_np(0.0, 0.048, s_w)
    hc_w = 0.0170 * (1.0 - t_root) + 0.0088 * t_root     # half-chord: 17 mm -> 8.8 mm (17.6 mm full chord!)
    hn_w = 0.0065 * (1.0 - t_root) + 0.0032 * t_root     # half-thick: 6.5 mm -> 3.2 mm (6.4 mm thick blade!)
    d_w_sec = sd_oct_section(c_w, n_w, hc_w, hn_w, ch=0.0038, rad=0.0014)
    # Clean termination at s=0.108 where the crisp CAD outer wing blade begins with matching cross-section
    d_w_len = np.maximum(-0.012 - s_w, s_w - 0.106)
    d_wing_root = smax_poly(d_w_sec, d_w_len, 0.0020)

    # Smooth autoclave-molded union of wing roots straight into saddle ventral keel!
    d_body = smin_poly(d_saddle, d_wing_root, 0.0135)

    # ------------------------------------------------------------------
    # PART D: SLEEK FACETED W7 NOSE POD + GRACEFUL D6/D2 CIRCULAR DUCT SHROUD
    # ------------------------------------------------------------------
    # Longitudinal nose coordinate u in [0, 1] from X=0.028 (waist) to X=0.326 (optic collar)
    u = np.clip((x - 0.028) / (0.326 - 0.028), 0.0, 1.0)

    # Slim, continuous predatory W7 vertical profile (ZERO step/bump behind the duct!):
    # Smooth unbroken dorsal line from waist (+25.5 mm) through duct deck (+23.5 mm) to optic collar (+16.5 mm)!
    z_top_n = 0.0258 - 0.0092 * smoothstep_np(0.05, 1.0, u)
    z_bot_n = -0.0230 + 0.0066 * smoothstep_np(0.28, 1.0, u)
    zc_n = 0.5 * (z_top_n + z_bot_n)
    hz_n = np.maximum(0.5 * (z_top_n - z_bot_n), 0.012)

    # Sleek W7 base nose half-width (21.5 mm at waist -> 28.0 mm mid-prow flare -> 16.8 mm at titanium optic collar)
    w_n = 0.0218 + 0.0075 * np.sin(np.pi * np.clip(u, 0.0, 1.0)) - 0.0052 * smoothstep_np(0.45, 1.0, u)

    # Crisp W7 diagonal faceted stealth shoulder bevel, smoothly blending to a clean oval collar seat near X=0.314
    t_collar = smoothstep_np(0.84, 0.96, u)
    ch_n = (0.0075 + 0.0045 * smoothstep_np(0.05, 0.42, u) * (1.0 - 0.45 * smoothstep_np(0.55, 1.0, u))) * (1.0 - 0.35 * t_collar)
    d_nose_oct = sd_oct_section(y, z - zc_n, w_n, hz_n, ch=ch_n, rad=0.0028)
    # Matching elliptical cross-section right at the titanium collar seam so carbon & titanium meet with ZERO octagon teeth!
    d_nose_ell = (np.sqrt((y / np.maximum(w_n, 1e-4)) ** 2 + ((z - zc_n) / np.maximum(hz_n, 1e-4)) ** 2) - 1.0) * np.minimum(w_n, hz_n)
    d_nose_sec = d_nose_oct * (1.0 - t_collar) + d_nose_ell * t_collar
    d_nose_x = np.maximum(0.024 - x, x - 0.316)
    d_nose_base = smax_poly(d_nose_sec, d_nose_x, 0.0020)

    # Sleek Horizontal Circular Duct Shroud (D6 direction + D2 liquid-carbon continuous flare!)
    dx_d = x - X_DUCT
    r_cyl = np.sqrt(dx_d * dx_d + y * y)
    # Match duct deck slope smoothly to z_top_n / z_bot_n at X_DUCT so there is ZERO collar ridge behind the duct!
    z_rel_d = z - (0.5 * (Z_DUCT_TOP + Z_DUCT_BOT))
    hz_d = 0.5 * (Z_DUCT_TOP - Z_DUCT_BOT)  # 23.0 mm half-height -> 46 mm slim total height!
    r_eff = R_SHROUD_OUT - 0.0042 * smoothstep_np(0.005, hz_d, np.abs(z_rel_d))
    d_duct_r = r_cyl - r_eff
    d_duct_z = np.abs(z_rel_d) - hz_d
    d_duct_outer = smax_poly(d_duct_r, d_duct_z, 0.0038)

    # Silky C2 liquid-carbon fairing (k=0.026!) blending the sleek W7 nose & prow smoothly into the circular shroud!
    d_nose = smin_poly(d_nose_base, d_duct_outer, 0.026)

    # Flush deck planarization strictly over the circular duct zone (r_cyl < R_SHROUD_OUT + 0.018):
    # Eliminates 100% of any raised smin collar ridge around the titanium bezel -> silky flush D6 top & bottom decks!
    w_deck = smoothstep_np(R_SHROUD_OUT + 0.026, R_SHROUD_OUT - 0.004, r_cyl)
    z_cap_top = z_top_n * (1.0 - w_deck) + Z_DUCT_TOP * w_deck
    z_cap_bot = z_bot_n * (1.0 - w_deck) + Z_DUCT_BOT * w_deck
    d_nose = smax_poly(d_nose, z - z_cap_top, 0.0032)
    d_nose = smax_poly(d_nose, z_cap_bot - z, 0.0032)

    # Merge monolithic nose seamlessly onto center saddle (continuous carbon body)
    d_full = smin_poly(d_body, d_nose, 0.0045)

    # ------------------------------------------------------------------
    # PART E: EXACT MILLIMETER-PRECISION SUBTRACTIONS (APPLIED LAST -> ZERO CLIPPING!)
    # ------------------------------------------------------------------
    # 1. RAZOR-CLEAN VERTICAL CIRCULAR ROTOR BORE (R = 44.0 mm, 100% unobstructed through-hole!)
    d_bore = r_cyl - R_BORE
    d_full = smax_poly(d_full, -d_bore, 0.0010)

    # 2. Smoothly relieved top & bottom bezel pockets (R = 50.4 mm) — overlapped cleanly by CAD titanium bezel lip!
    d_pocket_top = np.maximum(r_cyl - R_BEZEL_OUT, (Z_DUCT_TOP - 0.0030) - z)
    d_pocket_bot = np.maximum(r_cyl - R_BEZEL_OUT, z - (Z_DUCT_BOT + 0.0030))
    d_full = smax_poly(d_full, -d_pocket_top, 0.0016)
    d_full = smax_poly(d_full, -d_pocket_bot, 0.0016)

    # 3. Crisp 2.4 mm waist panel seam channel at X = +0.030 (for flush titanium inlay band!)
    d_seam = np.maximum(np.abs(x - 0.030) - 0.0012, -(d_nose_sec + 0.0016))
    d_full = np.maximum(d_full, -d_seam)

    # 4. Crisp beveled front face cut at X = +0.3140 so the titanium nose collar seats cleanly with ZERO overlap/merging!
    d_full = smax_poly(d_full, x - 0.3140, 0.0007)

    return d_full.astype(np.float32)


def build_sdf_monocoque_mesh(name, mat_id=M_FORGED_CARBON, part_id=P_CHASSIS):
    t0 = time.time()
    voxel = 0.00080  # 0.80 mm ultra-crisp aerospace precision!
    x0, x1 = -0.162, 0.326
    y0, y1 = -0.106, 0.106
    z0, z1 = -0.104, 0.038

    nx = int(math.ceil((x1 - x0) / voxel)) + 1
    ny = int(math.ceil((y1 - y0) / voxel)) + 1
    nz = int(math.ceil((z1 - z0) / voxel)) + 1
    print(f"[SDF] Grid {nx}x{ny}x{nz} ({nx*ny*nz/1e6:.1f}M voxels, {voxel*1000:.2f} mm)...")

    xs = (x0 + np.arange(nx, dtype=np.float32) * voxel)
    ys = (y0 + np.arange(ny, dtype=np.float32) * voxel)
    zs = (z0 + np.arange(nz, dtype=np.float32) * voxel)

    # Evaluate SDF in memory-lean X slabs -> single float32 array
    vol = np.empty((nx, ny, nz), dtype=np.float32)
    Y3, Z3 = np.meshgrid(ys, zs, indexing="ij")  # (ny, nz)
    slab = 24
    for i0 in range(0, nx, slab):
        i1 = min(i0 + slab, nx)
        X3 = xs[i0:i1, None, None]
        vol[i0:i1] = eval_monocoque_sdf_slice(X3, Y3[None, :, :], Z3[None, :, :])

    grid = openvdb.FloatGrid()
    grid.copyFromArray(vol)
    grid.gridClass = openvdb.GridClass.LEVEL_SET
    grid.transform = openvdb.createLinearTransform(voxelSize=voxel)
    # Extract adaptive quad-dominant isosurface (isovalue = 0.0)
    pts, tris, quads = grid.convertToPolygons(isovalue=0.0, adaptivity=0.0045)
    # Translate from voxel grid origin to world (x0, y0, z0)
    pts = pts.astype(np.float64)
    pts[:, 0] += x0
    pts[:, 1] += y0
    pts[:, 2] += z0

    me = bpy.data.meshes.new(name)
    faces = []
    if len(quads) > 0:
        faces.extend(quads.tolist())
    if len(tris) > 0:
        faces.extend(tris.tolist())
    me.from_pydata(pts.tolist(), [], faces)
    me.update()

    # Check winding (OpenVDB level-set can be inward-facing; ensure outward normals!)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()

    obj = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(obj)

    # Light taubin/corrective smooth to erase any sub-mm voxel micro-staircasing while keeping sharp edges!
    mod_sm = obj.modifiers.new("Smooth", "CORRECTIVE_SMOOTH")
    mod_sm.factor = 0.45
    mod_sm.iterations = 4
    mod_sm.smooth_type = "LENGTH_WEIGHTED"

    # Weighted normals for crisp CAD specular shading on flat facets & bevels
    for p in me.polygons:
        p.use_smooth = True

    obj["mat_id"] = mat_id
    obj["part_id"] = part_id
    print(f"[SDF] Built '{name}' in {time.time()-t0:.2f}s: {len(me.vertices):,} verts, {len(me.polygons):,} polys")
    return obj


# ==============================================================================
# 3. PRECISION HARD-SURFACE CAD HELPERS
# ==============================================================================
def link_bmesh(name, bm, mat_id, part_id=P_CHASSIS, smooth=True, auto_bevel=0.0, bevel_segs=2):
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
        bv.harden_normals = False
    obj["mat_id"] = mat_id
    obj["part_id"] = part_id
    return obj


def add_loft(bm, rings, close_u=True, cap_start=False, cap_end=False):
    b_rings = [[bm.verts.new(p) for p in ring] for ring in rings]
    n_u = len(b_rings[0])
    for r in range(len(b_rings) - 1):
        r0, r1 = b_rings[r], b_rings[r + 1]
        lim = n_u if close_u else n_u - 1
        for i in range(lim):
            j = (i + 1) % n_u
            try:
                bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            except ValueError:
                pass
    if cap_start and len(b_rings[0]) >= 3:
        try:
            bm.faces.new(list(reversed(b_rings[0])))
        except ValueError:
            pass
    if cap_end and len(b_rings[-1]) >= 3:
        try:
            bm.faces.new(b_rings[-1])
        except ValueError:
            pass
    return b_rings


def add_tube(bm, pts, radii, segs=12, cap_start=False, cap_end=False):
    rings = []
    n = len(pts)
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
            u = t.cross(ref).normalized()
        else:
            u = (prev_u - t * prev_u.dot(t)).normalized()
        v = t.cross(u).normalized()
        prev_u = u
        r = radii[idx] if isinstance(radii, (list, tuple)) else radii
        ring = []
        for s in range(segs):
            a = 2.0 * math.pi * s / segs
            ring.append(p + (u * math.cos(a) + v * math.sin(a)) * r)
        rings.append(ring)
    add_loft(bm, rings, close_u=True, cap_start=cap_start, cap_end=cap_end)


def add_uv_cable_tube(bm, uv_layer, pts, radius, segs=8):
    """Builds a smooth cable tube with exact (u = arc_length_m, v = theta) UVs for true Techflex diamond braiding!"""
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


def add_sculpted_capture_jaws(bm, x_base, direction, hy_in, hy_out, zt_in, zt_out, zb_in, zb_out,
                              top_ext=0.018, bot_ext=0.011, side_ext=0.005, wall=0.0030):
    """Flared wrap-around asymmetric carbon capture jaws (overhanging dorsal tongue + scalloped side cheeks)."""
    n_ang = 32
    rings = []
    for u in (0.0, 0.55, 1.0):
        ring_out, ring_in = [], []
        f = u * u * (3.0 - 2.0 * u)
        for k in range(n_ang):
            a = 2.0 * math.pi * k / n_ang
            ca, sa = math.cos(a), math.sin(a)
            ext = side_ext + max(sa, 0.0) ** 1.6 * (top_ext - side_ext) + max(-sa, 0.0) ** 1.6 * (bot_ext - side_ext)
            px = x_base + direction * (u * ext)
            ry = hy_in + (hy_out - hy_in) * f
            rz = (zt_in + (zt_out - zt_in) * f) if sa >= 0 else (zb_in + (zb_out - zb_in) * f)
            sc = 1.0 / ((abs(ca) ** 2.6 + abs(sa) ** 2.6) ** (1.0 / 2.6))
            ring_out.append(Vector((px, ca * sc * ry, 0.0024 + sa * sc * rz)))
            ring_in.append(Vector((px, ca * sc * max(ry - wall, 0.005), 0.0024 + sa * sc * max(rz - wall, 0.005))))
        rings.append((ring_out, ring_in))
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
    for k in range(n_ang):
        kn = (k + 1) % n_ang
        if direction > 0:
            bm.faces.new((vo[-1][k], vo[-1][kn], vi[-1][kn], vi[-1][k]))
        else:
            bm.faces.new((vo[-1][kn], vo[-1][k], vi[-1][k], vi[-1][kn]))


# ==============================================================================
# 4. BUILD ALL PRECISION CAD ASSEMBLIES
# ==============================================================================
def build_tail_cap_and_braided_cables():
    """
    User-locked T1 Dense Invisible-Rod Architecture:
      - Hidden central chamfered square-section structural spar bridging tail to saddle.
      - 72 ultra-dense, UV-mapped 45°/-45° Techflex braided cords in 3 packed tiers
        (24 full-360° inner blanket cords completely concealing the internal rod from EVERY angle
        + 4x6 CW ribbons + 4x6 CCW ribbons weaving cleanly over-and-under with proud organic waist!).
      - Sculpted asymmetric wrap-around carbon capture jaws on BOTH the aft tail housing
        (overhanging dorsal hood tongue) AND the center saddle rear cuff!
    """
    objs = []
    # Compact, taut 90 mm cable span (tail cap shifted +30 mm forward, main body untouched!)
    x_tail_f = -0.242
    x_sad_r = -0.152

    def oct_ring(x, hy, hz_top, hz_bot, ch, z_off=0.0):
        pts = [
            (hy - ch, hz_top + z_off), (hy, hz_top - ch + z_off),
            (hy, -hz_bot + ch + z_off), (hy - ch, -hz_bot + z_off),
            (-hy + ch, -hz_bot + z_off), (-hy, -hz_bot + ch + z_off),
            (-hy, hz_top - ch + z_off), (-hy + ch, hz_top + z_off),
        ]
        return [Vector((x, py, pz)) for py, pz in pts]

    # --- A. Transformed Aft Tail Housing + Flared Asymmetric Carbon Capture Jaws ---
    bm_tail = bmesh.new()
    rings = [
        oct_ring(-0.328, 0.0132, 0.0156, 0.0125, 0.0038),
        oct_ring(-0.320, 0.0160, 0.0185, 0.0145, 0.0044),
        oct_ring(-0.284, 0.0174, 0.0196, 0.0155, 0.0048),
        oct_ring(x_tail_f, 0.0182, 0.0205, 0.0160, 0.0050),
    ]
    add_loft(bm_tail, rings, close_u=True, cap_start=True, cap_end=True)
    for side in (-1.0, 1.0):
        bmesh.ops.create_cube(
            bm_tail, size=1.0,
            matrix=Matrix.Translation((-0.288, side * 0.0170, 0.002)) @ Matrix.Diagonal((0.028, 0.0022, 0.014, 1.0))
        )
    # Tightly-hugging tapered carbon capture boot (curves INWARD to grip & seal flush around the braided cables — ZERO trumpet gap!)
    add_sculpted_capture_jaws(
        bm_tail, x_base=x_tail_f - 0.002, direction=+1.0,
        hy_in=0.0182, hy_out=0.0156, zt_in=0.0182, zt_out=0.0168, zb_in=0.0182, zb_out=0.0166,
        top_ext=0.015, bot_ext=0.010, side_ext=0.005, wall=0.0024
    )
    objs.append(link_bmesh("Tail_Cap", bm_tail, M_FORGED_CARBON, P_CHASSIS, smooth=True, auto_bevel=0.0010, bevel_segs=2))

    # --- B. Transformed Saddle Rear Capture Cuff (curves INWARD to tightly hug & clamp the braided cable entry!) ---
    bm_scuff = bmesh.new()
    add_sculpted_capture_jaws(
        bm_scuff, x_base=x_sad_r + 0.008, direction=-1.0,
        hy_in=0.0190, hy_out=0.0156, zt_in=0.0188, zt_out=0.0166, zb_in=0.0184, zb_out=0.0168,
        top_ext=0.012, bot_ext=0.014, side_ext=0.010, wall=0.0024
    )
    objs.append(link_bmesh("Saddle_Capture_Cuff", bm_scuff, M_FORGED_CARBON, P_CHASSIS, smooth=True, auto_bevel=0.0009, bevel_segs=2))

    # --- C. Hidden Central Structural Square Carbon Spar (100% concealed inside dense 3-tier braided wrap!) ---
    bm_rod = bmesh.new()
    rod_rings = [
        oct_ring(x_tail_f - 0.014, 0.0068, 0.0068, 0.0068, 0.0020, z_off=0.0024),
        oct_ring(x_sad_r + 0.014,  0.0068, 0.0068, 0.0068, 0.0020, z_off=0.0024),
    ]
    add_loft(bm_rod, rod_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_bmesh("Cable_Internal_Spar", bm_rod, M_CARBON_DARK, P_CHASSIS, smooth=True))

    # --- D. Dense 3-Tier 72-Cord UV-Mapped Techflex Braided Harness (Rod Inside 100% Invisible!) ---
    bm_cables = bmesh.new()
    uv_l = bm_cables.loops.layers.uv.new("UVMap")
    x0, x1 = x_tail_f - 0.004, x_sad_r + 0.004

    def around_square_rod(t, ang, dr_radial, z_belly_droop=0.0036):
        ca, sa = math.cos(ang), math.sin(ang)
        sc = 1.0 / ((abs(ca) ** 3.4 + abs(sa) ** 3.4) ** (1.0 / 3.4))
        env = math.sin(math.pi * t) ** 1.12
        # Tight, proud organic swell (+4.2 mm over rod) tucking cleanly inside both capture jaws
        r_base = 0.0088 + 0.0040 * env + dr_radial
        py = ca * sc * r_base * 0.94
        pz = 0.0024 + sa * sc * r_base * 1.04 - z_belly_droop * env * (0.55 - 0.45 * sa)
        px = x0 + t * (x1 - x0)
        return Vector((px, py, pz))

    # Tier 1: 24 tightly-packed full-360° inner blanket cords (zero perimeter gaps -> 100% hides inner rod!)
    for i in range(24):
        a0 = 2.0 * math.pi * i / 24.0
        pts = []
        for k in range(24):
            t = k / 23.0
            ang = a0 + 0.22 * (3 * t * t - 2 * t * t * t)
            pts.append(around_square_rod(t, ang, dr_radial=0.0002, z_belly_droop=0.0024))
        add_uv_cable_tube(bm_cables, uv_l, pts, radius=0.00132, segs=6)

    # Tier 2 & 3: 8 coherent 6-cord braided ribbons (4 CW + 4 CCW = 48 cords!) covering every side & weaving cleanly over/under!
    ribbons = [
        # 4 CW ribbons on inner-outer tier (every 90° -> full 360° dense coverage!)
        (   0.0,  +72.0,  0.0024, 6),
        (  90.0,  +72.0,  0.0024, 6),
        ( 180.0,  +72.0,  0.0024, 6),
        ( 270.0,  +72.0,  0.0024, 6),
        # 4 CCW ribbons riding cleanly +2.35 mm proud outside CW ribbons (ZERO intersections!)
        (  45.0,  -68.0,  0.0048, 6),
        ( 135.0,  -68.0,  0.0048, 6),
        ( 225.0,  -68.0,  0.0048, 6),
        ( 315.0,  -68.0,  0.0048, 6),
    ]
    for a_deg, tw_deg, r_tier, n_cords in ribbons:
        for ci in range(n_cords):
            a_off = (ci - 0.5 * (n_cords - 1)) * math.radians(8.6)
            pts = []
            for k in range(28):
                t = k / 27.0
                s_curve = 3 * t * t - 2 * t * t * t
                ang = math.radians(a_deg) + a_off + math.radians(tw_deg) * s_curve
                env = math.sin(math.pi * t) ** 1.08
                dr = 0.0018 + (r_tier - 0.0018) * env
                pts.append(around_square_rod(t, ang, dr_radial=dr, z_belly_droop=0.0036))
            add_uv_cable_tube(bm_cables, uv_l, pts, radius=0.00124, segs=8)

    objs.append(link_bmesh("Tail_Braided_Cables", bm_cables, M_BRAID_CABLE, P_CHASSIS, smooth=True))
    return objs


def build_waist_inlay_band():
    """Razor-thin 2.2 mm FLUSH bead-blasted titanium panel seam band at X = +0.030 (matching w7_3_nose_orb.png!)."""
    bm = bmesh.new()
    # Exact cross-section matching the nose waist at X = +0.030 (w_n=21.8 mm, z in [-22.5, +24.8 mm])
    hy = 0.0220
    zt, zb = 0.0247, -0.0226
    ch = 0.0076

    def seam_ring(x, dr=0.0):
        pts = [
            (hy - ch + dr, zt + dr), (hy + dr, zt - ch + dr),
            (hy + dr, zb + ch - dr), (hy - ch + dr, zb - dr),
            (-hy + ch - dr, zb - dr), (-hy - dr, zb + ch - dr),
            (-hy - dr, zt - ch + dr), (-hy + ch - dr, zt + dr),
        ]
        return [Vector((x, py, pz)) for py, pz in pts]

    # Outer flush ring strip (2.2 mm wide, slight chamfer)
    rings = [
        seam_ring(0.0289, -0.0012),
        seam_ring(0.0291, 0.0001),
        seam_ring(0.0309, 0.0001),
        seam_ring(0.0311, -0.0012),
    ]
    add_loft(bm, rings, close_u=True)
    # Tiny flush titanium pin fastener on lower flank just forward of waist seam (exact detail from w7_3_nose_orb.png!)
    for side in (-1.0, 1.0):
        bmesh.ops.create_cone(
            bm, cap_ends=True, cap_tris=False, segments=14,
            radius1=0.0020, radius2=0.0018, depth=0.0025,
            matrix=Matrix.Translation((0.044, side * 0.0222, -0.011)) @ Matrix.Rotation(side * math.pi * 0.5, 4, "X")
        )
    return [link_bmesh("Waist_Titanium_Seam", bm, M_TITANIUM, P_CHASSIS, smooth=True)]


def build_duct_bezel_and_rotor():
    """
    Precision CAD Machined Titanium Intake/Exhaust Bezel Rings (D2) with 8 genuine
    counterbored Torx micro-socket bolts + Articulated 5-blade dark-carbon airfoil rotor
    + conical CNC spinner + wound copper stator + 3 slim lower stator struts + subtle
    3-blade counter-rotating lower exhaust stage.
    """
    objs = []

    # --- A. Top & Bottom Flush Machined Titanium Bezel Rings (45-deg bellmouth chamfer!) ---
    bm_bez = bmesh.new()
    segs = 80
    for is_top in (True, False):
        s = 1.0 if is_top else -1.0
        z_deck = Z_DUCT_TOP if is_top else Z_DUCT_BOT
        # Cross-section profile (r, z) with crisp overlapping outer machined lip flange
        # (eliminates 100% of voxel-edge scallops around the titanium-to-carbon joint!)
        prof = [
            (R_BORE,           z_deck - s * 0.0045),  # inner bore lip
            (R_BORE,           z_deck - s * 0.0020),  # start of 45-deg bellmouth chamfer
            (R_BORE + 0.0024,  z_deck + s * 0.0006),  # top inner chamfer edge (+0.6 mm crisp CNC lip)
            (R_BEZEL_OUT + 0.0004, z_deck + s * 0.0006),  # flat machined titanium face
            (R_BEZEL_OUT + 0.0016, z_deck - s * 0.0003),  # crisp 30-deg outer chamfer sealing cleanly over carbon!
            (R_BEZEL_OUT + 0.0016, z_deck - s * 0.0016),  # skirt seating cleanly into carbon deck
            (R_BEZEL_OUT - 0.0004, z_deck - s * 0.0034),  # seated deep inside SDF pocket
            (R_BORE + 0.0008,  z_deck - s * 0.0040),
        ]
        rings = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            ca, sa = math.cos(a), math.sin(a)
            rings.append([Vector((X_DUCT + ca * r, sa * r, z)) for r, z in prof])
        # Revolve closed profile
        b_rings = [[bm_bez.verts.new(p) for p in ring] for ring in rings]
        n_p = len(prof)
        for i in range(segs):
            j = (i + 1) % segs
            for k in range(n_p):
                kn = (k + 1) % n_p
                try:
                    if is_top:
                        bm_bez.faces.new((b_rings[i][k], b_rings[j][k], b_rings[j][kn], b_rings[i][kn]))
                    else:
                        bm_bez.faces.new((b_rings[i][k], b_rings[i][kn], b_rings[j][kn], b_rings[j][k]))
                except ValueError:
                    pass
    objs.append(link_bmesh("Duct_Titanium_Bezels", bm_bez, M_TITANIUM, P_CHASSIS, smooth=True))

    # --- B. Thin Dark-Carbon Inner Bore Liner Sleeve (guarantees 100% crisp dark cylindrical interior!) ---
    bm_lin = bmesh.new()
    z_t_in = Z_DUCT_TOP - 0.0036
    z_b_in = Z_DUCT_BOT + 0.0036
    r_in = R_BORE + 0.0001
    r_out = R_BORE + 0.0012
    l_rings = [
        [Vector((X_DUCT + math.cos(2*math.pi*i/segs)*r_in, math.sin(2*math.pi*i/segs)*r_in, z_b_in)) for i in range(segs)],
        [Vector((X_DUCT + math.cos(2*math.pi*i/segs)*r_in, math.sin(2*math.pi*i/segs)*r_in, z_t_in)) for i in range(segs)],
        [Vector((X_DUCT + math.cos(2*math.pi*i/segs)*r_out, math.sin(2*math.pi*i/segs)*r_out, z_t_in)) for i in range(segs)],
        [Vector((X_DUCT + math.cos(2*math.pi*i/segs)*r_out, math.sin(2*math.pi*i/segs)*r_out, z_b_in)) for i in range(segs)],
    ]
    add_loft(bm_lin, l_rings, close_u=True)
    objs.append(link_bmesh("Duct_Inner_Liner", bm_lin, M_CARBON_DARK, P_CHASSIS, smooth=True))

    # --- C. 8 Genuine Recessed Countersunk Torx Micro-Socket Bolts (D2 signature!) ---
    bm_b_ti = bmesh.new()
    bm_b_dk = bmesh.new()
    r_bolt_ring = 0.5 * (R_BORE + 0.0024 + R_BEZEL_OUT + 0.0004)
    for k in range(8):
        a = (k + 0.5) * (2.0 * math.pi / 8.0)  # offset 22.5° from centerline like D2
        bx = X_DUCT + math.cos(a) * r_bolt_ring
        by = math.sin(a) * r_bolt_ring
        bz = Z_DUCT_TOP + 0.00075
        # Countersunk flat beveled washer/flange (almost flush +0.35 mm, crisp!)
        bmesh.ops.create_cone(
            bm_b_ti, cap_ends=True, cap_tris=False, segments=16,
            radius1=0.00185, radius2=0.00165, depth=0.0005,
            matrix=Matrix.Translation((bx, by, bz))
        )
        # Dark recessed 6-lobe Torx hex drive well in center
        bmesh.ops.create_cone(
            bm_b_dk, cap_ends=True, cap_tris=False, segments=6,
            radius1=0.00088, radius2=0.00088, depth=0.00055,
            matrix=Matrix.Translation((bx, by, bz + 0.00010))
        )
    objs.append(link_bmesh("Duct_Torx_Flanges", bm_b_ti, M_TITANIUM, P_CHASSIS, smooth=True))
    objs.append(link_bmesh("Duct_Torx_Sockets", bm_b_dk, M_GUNMETAL, P_CHASSIS, smooth=False))

    # --- D. Deep Recessed Stator Housing + Wound Copper-Gold Coil + 3 Slim Radial Struts ---
    bm_st = bmesh.new()
    bmesh.ops.create_cone(
        bm_st, cap_ends=True, cap_tris=False, segments=32,
        radius1=0.0102, radius2=0.0106, depth=0.017,
        matrix=Matrix.Translation((X_DUCT, 0.0, -0.0095))
    )
    # 3 slim swept airfoil stator struts deep in the lower exhaust plane (Z = -0.0135)
    for k in range(3):
        a = k * (2.0 * math.pi / 3.0) + math.radians(30.0)
        ca, sa = math.cos(a), math.sin(a)
        tx, ty = -sa, ca
        s_rings = []
        for r in (0.0095, 0.026, R_BORE + 0.0012):
            cx, cy = X_DUCT + ca * r, sa * r
            ch, th = 0.0022, 0.0015
            s_rings.append([
                Vector((cx + tx * ch, cy + ty * ch, -0.0135)),
                Vector((cx, cy, -0.0135 + th)),
                Vector((cx - tx * ch, cy - ty * ch, -0.0135)),
                Vector((cx, cy, -0.0135 - th)),
            ])
        add_loft(bm_st, s_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_bmesh("Duct_Stator_Frame", bm_st, M_CARBON_DARK, P_CHASSIS, smooth=True))

    # Visible copper-gold electromagnetic stator coil band directly under the spinner hub!
    bm_cu = bmesh.new()
    for iz in range(5):
        zc = -0.0038 + iz * 0.00115
        bmesh.ops.create_cone(
            bm_cu, cap_ends=True, cap_tris=False, segments=36,
            radius1=0.0109, radius2=0.0109, depth=0.00095,
            matrix=Matrix.Translation((X_DUCT, 0.0, zc))
        )
    objs.append(link_bmesh("Duct_Copper_Stator", bm_cu, M_COPPER_COIL, P_CHASSIS, smooth=True))

    # --- E. ARTICULATED 5-BLADE TWISTED DARK-CARBON AIRFOIL ROTOR + CONICAL SPINNER (P_ROTOR_TOP) ---
    # Conical CNC gunmetal spinner (exact D6/D2 profile: sleek stepped cone + balance recess!)
    bm_sp = bmesh.new()
    sp_prof = [
        (0.0116, 0.0015),
        (0.0116, 0.0068),
        (0.0104, 0.0098),
        (0.0076, 0.0138),
        (0.0036, 0.0172),
        (0.0016, 0.0176),
        (0.0014, 0.0156),
        (0.0002, 0.0154),
    ]
    sp_segs = 36
    sp_rings = []
    for r, z in sp_prof:
        sp_rings.append([Vector((X_DUCT + math.cos(2*math.pi*i/sp_segs)*r, math.sin(2*math.pi*i/sp_segs)*r, z)) for i in range(sp_segs)])
    add_loft(bm_sp, sp_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_bmesh("Rotor_Top_Spinner", bm_sp, M_GUNMETAL, P_ROTOR_TOP, smooth=True))

    # 5 sculpted dark-carbon twisted airfoil blades (thick flared roots -> wide swept mid -> crisp tip!)
    bm_bl = bmesh.new()
    n_blades = 5
    r_tip = R_BORE - 0.0013  # 1.3 mm precision tip clearance!
    for b in range(n_blades):
        ang0 = b * (2.0 * math.pi / n_blades) + math.radians(14.0)
        b_rings = []
        # Radial stations from r=9.5mm (deep inside spinner hub) to r=42.7mm
        for k in range(10):
            u = k / 9.0
            r = 0.0095 + u * (r_tip - 0.0095)
            # Swept scimitar blade chord & thickness (sleek, thick aerodynamic root like D2!)
            chord = 0.0085 + 0.0082 * math.sin(math.pi * (0.15 + 0.72 * u)) * (1.0 - 0.25 * u * u)
            thick = 0.0026 * (1.0 - 0.62 * u) + 0.0007
            pitch = math.radians(32.0 - 17.0 * u)  # authentic aerodynamic blade twist!
            sweep = math.radians(10.0 * u * u)     # subtle forward/back scimitar curve
            ca, sa = math.cos(ang0 + sweep), math.sin(ang0 + sweep)
            tx, ty = -sa, ca  # tangential direction
            # Airfoil cross-section (10 pts, cambered)
            sec_pts = []
            for j in range(10):
                th_a = 2.0 * math.pi * j / 10.0
                xc = 0.5 * chord * math.cos(th_a)
                yc = 0.5 * thick * math.sin(th_a) + 0.0007 * (1.0 - math.cos(th_a) ** 2)
                # Rotate by pitch around radial axis
                ct = xc * math.cos(pitch) - yc * math.sin(pitch)
                cz = xc * math.sin(pitch) + yc * math.cos(pitch)
                px = X_DUCT + ca * r + tx * ct
                py = sa * r + ty * ct
                pz = 0.0052 + cz
                sec_pts.append(Vector((px, py, pz)))
            b_rings.append(sec_pts)
        add_loft(bm_bl, b_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_bmesh("Rotor_Top_Blades", bm_bl, M_CARBON_DARK, P_ROTOR_TOP, smooth=True))

    # --- F. Lower Counter-Rotating 3-Blade Exhaust Rotor (P_ROTOR_BOT, tucked cleanly below stator) ---
    bm_bl2 = bmesh.new()
    for b in range(3):
        ang0 = b * (2.0 * math.pi / 3.0) + math.radians(52.0)
        b_rings = []
        for k in range(7):
            u = k / 6.0
            r = 0.0092 + u * (r_tip - 0.0020 - 0.0092)
            chord = 0.0072 + 0.0052 * math.sin(math.pi * (0.2 + 0.68 * u))
            thick = 0.0018 * (1.0 - 0.55 * u) + 0.0005
            pitch = -math.radians(26.0 - 13.0 * u)
            ca, sa = math.cos(ang0), math.sin(ang0)
            tx, ty = -sa, ca
            sec_pts = []
            for j in range(8):
                th_a = 2.0 * math.pi * j / 8.0
                xc = 0.5 * chord * math.cos(th_a)
                yc = 0.5 * thick * math.sin(th_a)
                ct = xc * math.cos(pitch) - yc * math.sin(pitch)
                cz = xc * math.sin(pitch) + yc * math.cos(pitch)
                sec_pts.append(Vector((X_DUCT + ca * r + tx * ct, sa * r + ty * ct, -0.0078 + cz)))
            b_rings.append(sec_pts)
        add_loft(bm_bl2, b_rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_bmesh("Rotor_Bot_Blades", bm_bl2, M_CARBON_DARK, P_ROTOR_BOT, smooth=True))

    return objs


def build_nose_optic_and_chin_yoke_orb():
    """
    Exact W7 front assembly (w7_3_nose_orb.png):
      - Tapered bead-blasted titanium nose optic shroud + gunmetal retainer lip
      - PURE GLOSSY JET-BLACK OPTICAL SPHERE (zero blue tint!)
      - Twin CNC-milled flat-sided skeletonized titanium chin yoke arms with machined
        triangular lightening pockets (NOT round tubes!)
      - Slim 12.5 mm bead-blasted titanium meridian C-band collar arching over the
        upper-rear 125° of the frosted glass orb (NO giant silver dome helmet!)
      - Warm 3200K glowing frosted borosilicate orb (85%+ exposed!)
    """
    objs = []

    # --- A. Tapered Bead-Blasted Titanium Nose Optic Collar (X = 0.3142 .. 0.334) ---
    bm_col = bmesh.new()
    segs = 48
    # Precision-machined butt-joint titanium nose cap with recessed inner spigot (X=0.311..0.3142) + crisp 45° chamfered seam!
    # Carbon monocoque terminates cleanly at X=0.3140 (oval ry=17.5mm, rz=16.6mm, z0=0.0002) -> ZERO overlapping or merging!
    col_prof = [
        (0.3110, 0.0142, 0.0136, 0.0002),  # recessed inner sealing spigot tucked inside carbon bore
        (0.3142, 0.0166, 0.0158, 0.0002),  # crisp recessed shadow-gap shoulder right at X=0.3142
        (0.3154, 0.0176, 0.0168, 0.0002),  # flush machined titanium outer bevel matching carbon prow
        (0.3220, 0.0172, 0.0166, 0.0003),  # smooth aerodynamic taper toward nose optic
        (0.3290, 0.0158, 0.0156, 0.0004),
        (0.3340, 0.0148, 0.0148, 0.0005),
        (0.3340, 0.0132, 0.0132, 0.0005),
        (0.3280, 0.0126, 0.0126, 0.0005),
    ]
    rings = []
    for x, ry, rz, z0 in col_prof:
        rings.append([Vector((x, math.cos(2*math.pi*i/segs)*ry, z0 + math.sin(2*math.pi*i/segs)*rz)) for i in range(segs)])
    add_loft(bm_col, rings, close_u=True, cap_start=True, cap_end=True)
    objs.append(link_bmesh("Nose_Optic_Titanium_Collar", bm_col, M_TITANIUM, P_CHASSIS, smooth=True))

    # Gunmetal inner optic bezel lip
    bm_lip = bmesh.new()
    l_rings = []
    for x, r in [(0.332, 0.0144), (0.337, 0.0142), (0.337, 0.0133), (0.331, 0.0130)]:
        l_rings.append([Vector((x, math.cos(2*math.pi*i/segs)*r, OPTIC_C.z + math.sin(2*math.pi*i/segs)*r)) for i in range(segs)])
    add_loft(bm_lip, l_rings, close_u=True)
    objs.append(link_bmesh("Nose_Optic_Gunmetal_Lip", bm_lip, M_GUNMETAL, P_CHASSIS, smooth=True))

    # --- B. PURE GLOSSY JET-BLACK OPTICAL SPHERE (P_OPTIC, ZERO BLUE TINT!) ---
    bm_op = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_op, u_segments=40, v_segments=24, radius=OPTIC_R,
        matrix=Matrix.Translation(OPTIC_C)
    )
    objs.append(link_bmesh("Nose_Black_Optic_Sphere", bm_op, M_BLACK_OPTIC, P_OPTIC, smooth=True))

    # --- C. Twin MONOLITHIC 5-Axis CNC-Milled Skeletonized Titanium Chin Yoke Arms (w7_3_nose_orb.png!) ---
    # Each arm is ONE SINGLE CONTINUOUS SOLID CNC PLATE (zero segmented bar seams!) with a clean
    # machined triangular lightening cutout pocket right through the web, sculpted on an angled plane
    # splaying smoothly from the forward carbon chin down to the gimbal pivot ears!
    bm_yoke = bmesh.new()
    # Flush chin mounting saddle plate tucked cleanly under the forward carbon nose
    bmesh.ops.create_cube(
        bm_yoke, size=1.0,
        matrix=Matrix.Translation((0.292, 0.0, -0.0170)) @ Matrix.Diagonal((0.036, 0.022, 0.0040, 1.0))
    )

    for side in (-1.0, 1.0):
        # Define arm in a clean 2D parametric sheet (u_x along X, v_t in [0..1] top-to-bottom along splay):
        # Maps (x, v_t) -> 3D point on the sleek splayed bracket plane, extruded by ±half_thick!
        half_t = 0.0017  # crisp 3.4 mm CNC plate thickness
        def arm_pt(x_val, vt, d_n=0.0):
            # vt=0 at chin Z=-0.0165 (Y=±12.5 mm), vt=1 at gimbal pivot Z=-0.071 (Y=±39.2 mm -> cleanly OUTSIDE polar cup!)
            z_val = -0.0165 + vt * (ORB_PIVOT.z - (-0.0165))
            y_val = side * (0.0125 + (ORB_R + 0.0047 - 0.0125) * (vt ** 0.86))
            n_out = Vector((0.0, side * 0.91, 0.41)).normalized()
            return Vector((x_val, y_val, z_val)) + n_out * d_n

        # Outer loop (8 pts) & Inner triangular lightening cutout loop (8 matching pts) -> 100% watertight quad ring!
        # Sweeps cleanly from forward carbon chin (X=0.276..0.310) directly to the orb's equatorial poles (X=0.326, Z=-0.071)!
        outer_2d = [
            (0.275, 0.00),  # 0: top-rear
            (0.310, 0.00),  # 1: top-front
            (0.319, 0.25),  # 2: upper-front
            (0.327, 0.65),  # 3: lower-front
            (0.332, 0.96),  # 4: boss-front
            (0.320, 0.98),  # 5: boss-rear
            (0.304, 0.65),  # 6: lower-rear
            (0.285, 0.28),  # 7: upper-rear
        ]
        # Clean machined triangular lightening pocket inside the CNC bracket (ample solid metal around lower boss!)
        inner_2d = [
            (0.285, 0.14),  # 0: top-rear inside
            (0.305, 0.14),  # 1: top-front inside
            (0.313, 0.28),  # 2: upper-front inside
            (0.319, 0.56),  # 3: lower-front inside
            (0.321, 0.70),  # 4: apex-front inside
            (0.317, 0.71),  # 5: apex-rear inside
            (0.308, 0.54),  # 6: lower-rear inside
            (0.292, 0.28),  # 7: upper-rear inside
        ]
        n_lp = len(outer_2d)
        vo_f = [bm_yoke.verts.new(arm_pt(px, pv, +half_t)) for px, pv in outer_2d]
        vo_b = [bm_yoke.verts.new(arm_pt(px, pv, -half_t)) for px, pv in outer_2d]
        vi_f = [bm_yoke.verts.new(arm_pt(px, pv, +half_t)) for px, pv in inner_2d]
        vi_b = [bm_yoke.verts.new(arm_pt(px, pv, -half_t)) for px, pv in inner_2d]
        for i in range(n_lp):
            j = (i + 1) % n_lp
            bm_yoke.faces.new((vo_f[i], vo_f[j], vi_f[j], vi_f[i]))
            bm_yoke.faces.new((vo_b[j], vo_b[i], vi_b[i], vi_b[j]))
            bm_yoke.faces.new((vo_f[j], vo_f[i], vo_b[i], vo_b[j]))
            bm_yoke.faces.new((vi_f[i], vi_f[j], vi_b[j], vi_b[i]))

        # Outer machined CNC trunnion boss at exact equatorial pole + coaxial axle neck bridging cleanly into polar cup!
        p_bot = Vector((ORB_PIVOT.x, side * (ORB_R + 0.0047), ORB_PIVOT.z))
        bmesh.ops.create_cone(
            bm_yoke, cap_ends=True, cap_tris=False, segments=28,
            radius1=0.0074, radius2=0.0068, depth=0.0046,
            matrix=Matrix.Translation(p_bot) @ Matrix.Rotation(side * math.pi * 0.5, 4, "X")
        )
        # Coaxial titanium trunnion neck bridging inner polar cup (ORB_R+1.6mm) cleanly to outer yoke boss (ORB_R+4.7mm)!
        p_neck = Vector((ORB_PIVOT.x, side * (ORB_R + 0.0028), ORB_PIVOT.z))
        bmesh.ops.create_cone(
            bm_yoke, cap_ends=True, cap_tris=False, segments=24,
            radius1=0.0048, radius2=0.0048, depth=0.0044,
            matrix=Matrix.Translation(p_neck) @ Matrix.Rotation(side * math.pi * 0.5, 4, "X")
        )

    objs.append(link_bmesh("Chin_Titanium_Yoke", bm_yoke, M_TITANIUM, P_CHASSIS, smooth=True, auto_bevel=0.00055, bevel_segs=2))

    # --- D. Direct Polar Spherical-Cup Clamping Trunnions + Dark Elastomer Gaskets (NO ARC BRACE, ZERO CLIPPING!) ---
    bm_cup = bmesh.new()
    bm_gask = bmesh.new()
    n_c = 32
    for side in (-1.0, 1.0):
        # Sleek low-profile spherical polar cup (max r_off = 1.9 mm -> stays 100% INSIDE the yoke arm plane!)
        c_rings = []
        for phi_deg, r_off in [(19.0, 0.0001), (18.5, 0.0014), (12.5, 0.0018), (6.0, 0.0019)]:
            phi = math.radians(phi_deg)
            rr = (ORB_R + r_off) * math.sin(phi)
            yy = side * (ORB_R + r_off) * math.cos(phi)
            c_rings.append([
                Vector((ORB_C.x + math.cos(2*math.pi*i/n_c)*rr, yy, ORB_C.z + math.sin(2*math.pi*i/n_c)*rr))
                for i in range(n_c)
            ])
        if side < 0:
            c_rings = [list(reversed(r)) for r in c_rings]
        add_loft(bm_cup, c_rings, close_u=True, cap_start=True, cap_end=True)

        # Dark gunmetal / FKM silicone vibration-damping O-ring collar seating directly against the glass orb!
        g_rings = []
        for phi_deg, r_off in [(20.6, -0.0003), (20.2, 0.0009), (17.8, 0.0009), (17.5, -0.0003)]:
            phi = math.radians(phi_deg)
            rr = (ORB_R + r_off) * math.sin(phi)
            yy = side * (ORB_R + r_off) * math.cos(phi)
            g_rings.append([
                Vector((ORB_C.x + math.cos(2*math.pi*i/n_c)*rr, yy, ORB_C.z + math.sin(2*math.pi*i/n_c)*rr))
                for i in range(n_c)
            ])
        if side < 0:
            g_rings = [list(reversed(r)) for r in g_rings]
        add_loft(bm_gask, g_rings, close_u=True)

        # Recessed dark gunmetal coaxial Torx trunnion pivot screw seated flush on outer face of yoke boss
        bmesh.ops.create_cone(
            bm_gask, cap_ends=True, cap_tris=False, segments=6,
            radius1=0.0028, radius2=0.0028, depth=0.0056,
            matrix=Matrix.Translation((ORB_PIVOT.x, side * (ORB_R + 0.0049), ORB_PIVOT.z)) @ Matrix.Rotation(side * math.pi * 0.5, 4, "X")
        )
    objs.append(link_bmesh("Orb_Polar_Ti_Cups", bm_cup, M_TITANIUM, P_ORB_GIMBAL, smooth=True))
    objs.append(link_bmesh("Orb_Polar_Gaskets_Screws", bm_gask, M_GUNMETAL, P_ORB_GIMBAL, smooth=True))

    # --- E. Warm 3200K Glowing Frosted-Glass Orb (P_ORB_GIMBAL) ---
    bm_orb = bmesh.new()
    bmesh.ops.create_uvsphere(
        bm_orb, u_segments=48, v_segments=32, radius=ORB_R,
        matrix=Matrix.Translation(ORB_C)
    )
    objs.append(link_bmesh("Orb_Frosted_Lantern", bm_orb, M_ORB_GLOW, P_ORB_GIMBAL, smooth=True))

    return objs


def build_outer_wings_and_3chamber_louvers():
    """
    Monolithic outer stealth-faceted forged-carbon wings continuing smoothly from
    the OpenVDB SDF wing-root necks at s=0.095 m, expanding crisply at the W7
    signature shoulder step (s=0.112..0.136 m) from 18 mm -> 46 mm stealth airfoil
    blade, plus bold 3-chamber architectural underside louver pods (w7_4_wing_louvers.png!).
    """
    objs = []
    bm_wing = bmesh.new()
    bm_louv = bmesh.new()
    bm_cav = bmesh.new()

    for side in (1.0, -1.0):
        orig = Vector((WING_ORIGIN_L.x, side * WING_ORIGIN_L.y, WING_ORIGIN_L.z))
        w_dir = Vector((WING_DIR_L.x, side * WING_DIR_L.y, WING_DIR_L.z)).normalized()
        w_ch = Vector((WING_CHORD_L.x, side * WING_CHORD_L.y, WING_CHORD_L.z)).normalized()
        w_nm = w_dir.cross(w_ch).normalized()
        if w_nm.z < 0:
            w_nm = -w_nm
        # Re-orthogonalize chord
        w_ch = w_nm.cross(w_dir).normalized()
        if w_ch.x < 0:
            w_ch = -w_ch

        # Wing blade stations (s_along_span, c_le_front, c_te_rear, half_thick, camber)
        # Starts inside SDF neck at s=0.092 m with exact matching 17.6 mm x 6.4 mm cross-section!
        stations = [
            (0.092,  0.0088, -0.0088, 0.0032, 0.0005),
            (0.112,  0.0092, -0.0092, 0.0032, 0.0006),
            # Signature W7 stepped organic chord expansion shoulder!
            (0.136,  0.0185, -0.0265, 0.0044, 0.0014),
            (0.215,  0.0175, -0.0260, 0.0042, 0.0014),
            (0.305,  0.0145, -0.0225, 0.0036, 0.0011),
            (0.362,  0.0090, -0.0135, 0.0022, 0.0006),
            (0.372,  0.0045, -0.0075, 0.0012, 0.0002),
        ]
        rings = []
        for s, cf, cr, ht, cam in stations:
            c_mid = 0.5 * (cf + cr)
            w_c = cf - cr
            p0 = orig + w_dir * s
            # 8-point chiseled stealth airfoil (crisp dorsal ridge crease like w7_4_wing_louvers.png!)
            prof = [
                (cf, 0.0),
                (c_mid + 0.25 * w_c, ht + cam),
                (c_mid - 0.15 * w_c, ht * 0.92 + cam),
                (cr, 0.0),
                (c_mid - 0.15 * w_c, -ht * 0.72),
                (c_mid + 0.25 * w_c, -ht * 0.80),
            ]
            ring = [p0 + w_ch * pc + w_nm * pn for pc, pn in prof]
            if side < 0:
                ring = list(reversed(ring))
            rings.append(ring)
        add_loft(bm_wing, rings, close_u=True, cap_start=True, cap_end=True)

        # --- Bold 3-Chamber Architectural Underside Louver Pod (s = 0.140 .. 0.296 m) ---
        # Exact anatomy of w7_4_wing_louvers.png:
        # Outer tapered rectangular carbon shroud (28 mm wide x 17 mm deep) open on the underside
        # into 3 bold dark deeply-recessed bays separated by 4 crisp 2.8 mm carbon transverse ribs!
        s0, s1 = 0.142, 0.294
        c_front, c_rear = 0.0085, -0.0195
        n_top, n_bot = -0.0022, -0.0192
        wall = 0.0028

        def add_wing_box(bm_t, sa, sb, ca, cb, na, nb):
            # Clean 8-vert oriented box in wing frame
            r0 = [
                orig + w_dir * sa + w_ch * ca + w_nm * na,
                orig + w_dir * sa + w_ch * cb + w_nm * na,
                orig + w_dir * sa + w_ch * cb + w_nm * nb,
                orig + w_dir * sa + w_ch * ca + w_nm * nb,
            ]
            r1 = [
                orig + w_dir * sb + w_ch * ca + w_nm * na,
                orig + w_dir * sb + w_ch * cb + w_nm * na,
                orig + w_dir * sb + w_ch * cb + w_nm * nb,
                orig + w_dir * sb + w_ch * ca + w_nm * nb,
            ]
            if side < 0:
                r0 = list(reversed(r0))
                r1 = list(reversed(r1))
            add_loft(bm_t, [r0, r1], close_u=True, cap_start=True, cap_end=True)

        # Front & rear longitudinal side walls of the louver pod
        add_wing_box(bm_louv, s0, s1, c_front, c_front - wall, n_top, n_bot)
        add_wing_box(bm_louv, s0, s1, c_rear + wall, c_rear, n_top, n_bot)
        # 4 transverse ribs dividing the housing into 3 crisp architectural bays!
        n_bays = 3
        for bi in range(n_bays + 1):
            sb_c = s0 + (s1 - s0) * (bi / n_bays)
            sa_r = max(s0, sb_c - wall * 0.65)
            sb_r = min(s1, sb_c + wall * 0.65)
            add_wing_box(bm_louv, sa_r, sb_r, c_front, c_rear, n_top, n_bot)
        # Deep matte-black recessed backing ceiling inside the 3 chambers
        add_wing_box(bm_cav, s0 + wall * 0.5, s1 - wall * 0.5, c_front - wall * 0.8, c_rear + wall * 0.8, n_top, n_top - 0.0030)

    objs.append(link_bmesh("Wings_Outer_Blades", bm_wing, M_FORGED_CARBON, P_CHASSIS, smooth=True, auto_bevel=0.0007, bevel_segs=2))
    objs.append(link_bmesh("Wings_Louver_Shroud", bm_louv, M_FORGED_CARBON, P_CHASSIS, smooth=True, auto_bevel=0.0006, bevel_segs=2))
    objs.append(link_bmesh("Wings_Louver_Cavities", bm_cav, M_CARBON_DARK, P_CHASSIS, smooth=False))
    return objs


# ==============================================================================
# 5. EXPORT REAL-TIME WEBGPU HMESH + RIG JSON
# ==============================================================================
def export_hmesh_and_rig(objs):
    """
    Exports clean, lightweight WebGPU .hmesh (same 36-byte vertex format as Jeep:
    pos[3], nrm[3], uv[2], mat_id:u16, part_id:u16 -> Wait: exact format matching scene03_jeep.hmesh!).
    Let's verify exact stride: pos(3f)+nrm(3f)+uv(2f)+part(u16)+mat(u16) = 36 bytes!
    """
    deps = bpy.context.evaluated_depsgraph_get()
    all_verts = []
    all_indices = []
    v_offset = 0

    for obj in objs:
        # For the high-res OpenVDB monocoque, temporarily decimate a clean WebGPU copy to ~16k tris
        # while keeping the full ultra-crisp mesh untouched for Cycles studio renders!
        is_mono = (obj.name == "Monocoque_Carbon")
        eval_obj = obj.evaluated_get(deps)
        me = eval_obj.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(me)
        eval_obj.to_mesh_clear()

        if is_mono and len(bm.faces) > 12000:
            # Build clean temp object for Collapse Decimate to ~14k tris for 60 FPS WebGPU
            tmp_me = bpy.data.meshes.new("_tmp_dec")
            bm.to_mesh(tmp_me)
            bm.free()
            tmp_obj = bpy.data.objects.new("_tmp_dec", tmp_me)
            bpy.context.collection.objects.link(tmp_obj)
            dec = tmp_obj.modifiers.new("Dec", "DECIMATE")
            dec.ratio = min(1.0, 12000.0 / max(len(tmp_me.polygons), 1))
            d2 = bpy.context.evaluated_depsgraph_get()
            me2 = tmp_obj.evaluated_get(d2).to_mesh()
            bm = bmesh.new()
            bm.from_mesh(me2)
            tmp_obj.evaluated_get(d2).to_mesh_clear()
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            bpy.data.meshes.remove(tmp_me, do_unlink=True)

        bmesh.ops.triangulate(bm, faces=bm.faces)
        bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
        bm.verts.ensure_lookup_table()
        bm.normal_update()

        mat_id = int(obj.get("mat_id", 0))
        part_id = int(obj.get("part_id", 0))
        uv_layer = bm.loops.layers.uv.active
        local_map = {}
        for f in bm.faces:
            for l in f.loops:
                v = l.vert
                n = v.normal if f.smooth else f.normal
                if uv_layer is not None:
                    uv_u, uv_v = l[uv_layer].uv.x, l[uv_layer].uv.y
                else:
                    uv_u = v.co.x * 3.0 + v.co.y * 1.5
                    uv_v = v.co.z * 3.0 + v.co.y * 2.0
                key = (v.index, round(n.x, 3), round(n.y, 3), round(n.z, 3), round(uv_u, 3), round(uv_v, 3))
                if key not in local_map:
                    local_map[key] = v_offset
                    # Exact 48-byte Scene 03 loadHMesh vertex format: pos(3f), nrm(3f), uv(2f), vcol(4f)
                    # vcol = (mat_id / 16.0, ao, 0.0, part_id)
                    ao_v = 0.65 if obj.name in ("Duct_Inner_Liner", "Wings_Louver_Cavities", "Cable_Internal_Spar") else 1.0
                    all_verts.append((v.co.x, v.co.y, v.co.z, n.x, n.y, n.z, uv_u, uv_v, mat_id / 16.0, ao_v, 0.0, float(part_id)))
                    v_offset += 1
                all_indices.append(local_map[key])
        bm.free()

    n_verts = len(all_verts)
    n_idx = len(all_indices)
    n_tris = n_idx // 3
    out_hmesh = os.path.join(OUT_ASSETS, "scene03_highland_drone.hmesh")
    with open(out_hmesh, "wb") as f:
        # Exact Scene 03 loadHMesh header: magic 'HMSH', version=1, n_verts, n_tris (16 bytes)
        f.write(struct.pack("<4sIII", b"HMSH", 1, n_verts, n_tris))
        for row in all_verts:
            f.write(struct.pack("<12f", *row))
        f.write(struct.pack(f"<{n_idx}I", *all_indices))

    rig = {
        "name": "scene03_highland_drone_w7_d6d2",
        "units": "meters",
        "forward": [1, 0, 0],
        "up": [0, 0, 1],
        "parts": [
            {"id": P_CHASSIS,    "name": "chassis",     "pivot": [0.0, 0.0, 0.0], "axis": [0, 0, 1]},
            {"id": P_ROTOR_TOP,  "name": "rotor_top",   "pivot": [X_DUCT, 0.0, 0.0052], "axis": [0, 0, 1]},
            {"id": P_ROTOR_BOT,  "name": "rotor_bot",   "pivot": [X_DUCT, 0.0, -0.0078], "axis": [0, 0, -1]},
            {"id": P_OPTIC,      "name": "black_optic", "pivot": [OPTIC_C.x, OPTIC_C.y, OPTIC_C.z], "axis": [0, 0, 1]},
            {"id": P_ORB_GIMBAL, "name": "orb_gimbal",  "pivot": [ORB_PIVOT.x, ORB_PIVOT.y, ORB_PIVOT.z], "axis": [0, 1, 0]},
        ],
        "orb_center_local": [ORB_C.x, ORB_C.y, ORB_C.z],
        "orb_radius_m": ORB_R,
        "duct_center_local": [X_DUCT, 0.0, 0.0],
        "duct_bore_radius_m": R_BORE,
        "materials": [
            "forged_carbon", "carbon_dark", "titanium", "gunmetal",
            "braid_cable", "black_optic", "copper_coil", "orb_glow"
        ],
        "verts": n_verts,
        "tris": n_idx // 3,
    }
    out_rig = os.path.join(OUT_ASSETS, "scene03_highland_drone_rig.json")
    with open(out_rig, "w") as f:
        json.dump(rig, f, indent=2)
    print(f"Exported {os.path.basename(out_hmesh)}: {n_verts:,} verts, {n_idx//3:,} tris ({os.path.getsize(out_hmesh)/1024:.1f} KB)")


# ==============================================================================
# 6. DRAMATIC INDUSTRIAL-DESIGN CYCLES STUDIO RENDERING (5 ANGLES + CONTACT SHEET)
# ==============================================================================
def setup_studio_and_render():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 96
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.cycles.transparent_max_bounces = 4
    sc.render.resolution_x = 1280
    sc.render.resolution_y = 720
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 94

    # Try Metal GPU
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        sc.cycles.device = "GPU"
        print("[cycles] Using METAL GPU")
    except Exception as e:
        print("[cycles] CPU fallback:", e)
        sc.cycles.device = "CPU"

    # AgX clean industrial-design studio look
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = -0.15

    # Clean dark-cool industrial-design cyclorama world (makes stealth black forged carbon & titanium pop!)
    world = bpy.data.worlds.new("StudioWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Color"].default_value = (0.20, 0.22, 0.24, 1.0)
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

    # Controlled 3-Point Studio Rim Lighting (keeps forged carbon DEEP STEALTH BLACK with crisp satin edge highlights!)
    def add_area(name, loc, tgt, energy, size_x, size_y, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = "RECTANGLE"
        ld.size = size_x
        ld.size_y = size_y
        ld.energy = energy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    # Overhead long softbox strip (sleek continuous satin highlight along dorsal carbon spine & titanium bezel)
    add_area("Key_TopStrip", (0.05, -0.35, 1.15), (0.04, 0.0, 0.0), 42.0, 1.40, 0.32, (0.97, 0.99, 1.0))
    # Crisp cool rim light from back-right (sculpts saddle hollow window & fine braided cable sheen)
    add_area("Rim_Back", (-0.55, 0.85, 0.55), (0.0, 0.0, -0.02), 45.0, 0.90, 0.45, (0.86, 0.92, 1.0))
    # Soft front-left fill (reveals louver bays, chin yoke cutouts & pure black optic catchlight!)
    add_area("Fill_FrontLeft", (0.85, -0.95, 0.12), (0.12, 0.0, -0.04), 24.0, 0.95, 0.65, (0.94, 0.96, 1.0))
    # Subtle lower bounce card
    add_area("Bounce_Low", (0.10, -0.45, -0.85), (0.05, 0.0, -0.04), 16.0, 1.20, 0.70, (0.88, 0.91, 0.96))

    # Point light inside the warm 3200K orb so it physically illuminates the titanium yoke & carbon chin!
    pl = bpy.data.lights.new("Orb_PointLight", "POINT")
    pl.energy = 1.4
    pl.shadow_soft_size = 0.032
    pl.color = (1.0, 0.72, 0.36)
    plo = bpy.data.objects.new("Orb_PointLight", pl)
    bpy.context.collection.objects.link(plo)
    plo.location = ORB_C

    cam_d = bpy.data.cameras.new("StudioCam")
    cam_d.clip_start = 0.005
    cam = bpy.data.objects.new("StudioCam", cam_d)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam

    views = [
        # 1. Exact W7 hero side-3/4 angle (FULL drone cleanly framed from tail tip to orb & both louver wingtips!)
        ("01_hero_side34.jpg",    (0.26, -1.24, 0.14),   (0.02, 0.00, -0.092), 54.0),
        # 2. Macro of the horizontal D6/D2 circular duct, 8 Torx bolts, 5-blade rotor, spinner & copper stator
        ("02_duct_macro.jpg",     (0.32, -0.17, 0.16),   (0.165, 0.00, 0.001), 82.0),
        # 3. Top-front 3/4 overview showing full continuous carbon flare around circular duct + hollow saddle + wings
        ("03_top_34.jpg",         (0.64, -0.74, 0.50),   (0.03, 0.00, -0.04),  60.0),
        # 4. Macro of the dense invisible-rod braided cable bridge + sculpted capture jaws + hollow center saddle
        ("04_saddle_cables.jpg",  (-0.18, -0.38, 0.045), (-0.185, 0.00, -0.002), 78.0),
        # 5. Macro of the front black optic sphere + monolithic CNC titanium chin yoke + slim C-band + warm 3200K orb
        ("05_front_yoke_orb.jpg", (0.50, -0.25, -0.01),  (0.305, 0.00, -0.042), 82.0),
    ]

    rendered = []
    for fname, loc, tgt, lens in views:
        cam.location = Vector(loc)
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        cam_d.lens = lens
        out_p = os.path.join(OUT_RENDERS, fname)
        sc.render.filepath = out_p
        bpy.ops.render.render(write_still=True)
        print(f"Rendered: {out_p}")
        rendered.append(out_p)
    return rendered


def main():
    clear_scene()
    mats = make_materials()

    objs = []
    # 1. Monolithic OpenVDB SDF Forged-Carbon Monocoque (Saddle + Wing Roots + Faceted Nose + Horizontal Duct Flare)
    objs.append(build_sdf_monocoque_mesh("Monocoque_Carbon", M_FORGED_CARBON, P_CHASSIS))
    # 2. Tail Cap + 26 Fine 3.1 mm Braided Techflex Cables
    objs.extend(build_tail_cap_and_braided_cables())
    # 3. Flush 2.2 mm Titanium Waist Inlay Seam Ring
    objs.extend(build_waist_inlay_band())
    # 4. Precision CAD Titanium Duct Bezels + 8 Counterbored Torx Bolts + 5-Blade Rotor + Spinner + Copper Stator
    objs.extend(build_duct_bezel_and_rotor())
    # 5. Tapered Titanium Nose Collar + Pure Glossy Jet-Black Optic + CNC Skeletonized Chin Yoke + Slim C-Band + Orb
    objs.extend(build_nose_optic_and_chin_yoke_orb())
    # 6. Outer Stealth Airfoil Wings + Bold 3-Chamber Architectural Underside Louver Pods
    objs.extend(build_outer_wings_and_3chamber_louvers())

    # Assign Cycles materials
    for obj in objs:
        mid = int(obj.get("mat_id", 0))
        obj.data.materials.clear()
        obj.data.materials.append(mats[mid])

    # Export clean real-time WebGPU .hmesh + rig JSON
    export_hmesh_and_rig(objs)

    # Save production .blend
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"Saved .blend: {OUT_BLEND}")

    # Render all 5 studio Cycles views
    setup_studio_and_render()


if __name__ == "__main__":
    main()
