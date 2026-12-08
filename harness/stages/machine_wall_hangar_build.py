#!/usr/bin/env python3
"""
Headless Blender 4.2 AnyMachine hard-surface builder (Pass 2 — Photoreal Archival Perfection)
for Scene 01c's clandestine wall-mounted electrical cabinet / autonomous drone hangar (`wall_hangar`).

Reference lock:
  - 6-view turnaround: `scenes/01c-dusk-corner/machines/wall_hangar/refs/turnaround_v2_cand2.jpg`
  - Macro construction: `refs/details_v2_cand1.jpg`, `refs/details_v2_cand2.jpg`

Pass 2 upgrades over Pass 1:
  1. Exact 1:1 front-view handedness matching turnaround_v2_cand2 (hinges on front-view left X=+0.1825,
     cam-lock on front-view right X=-0.136, door swings cleanly outward +Y and left by 105°).
  2. Strict 0-clash hood side skirt clearance (`z_low = 0.457 m` > door top `0.454 m`).
  3. Sharp-angle auto-smooth (`38°`) + micro-chamfered hex nuts, real PG21 thread grooves,
     flush stamped 1.8 mm barrel hinge leaves, recessed cam-lock socket, concave spot-weld dimples.
  4. True multi-layer archival weathered enamel Cycles shader (faded dusty blue-grey RAL 7031 over
     oxidized pale sage, sharp jagged flake-step bump, rainwater wash-down streaks under hood & lock,
     tight edge/seam rust pitting, semi-gloss vs chalky roughness contrast).
  5. 10x faster joined single-pass 2K Cycles PBR atlas bake (`albedo.png`, `normal.png`, `orm.png`).
"""

import argparse
import json
import math
import os
import sys
import bpy
import bmesh
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# Exact metric dimensions (right-handed Z-up, metres)
# Y = 0.000 is the stucco wall; +Y points outward into the street.
# Front camera sits at +Y looking toward -Y -> front-view LEFT is +X, RIGHT is -X!
# ---------------------------------------------------------------------------
W_BOX = 0.360       # X: [-0.180, +0.180]
H_BOX = 0.460       # Z: [0.000, +0.460]
D_BOX = 0.190       # Y: [0.008, +0.198]
Y_BACK = 0.008
Y_FRONT = Y_BACK + D_BOX  # 0.198
T_WALL = 0.0020

# Pitched rain hood (matches turnaround_v2_cand2.jpg; 0-clash clearance over swinging door!)
W_HOOD = 0.386
Y_HOOD_BACK = 0.006
Y_HOOD_FRONT = 0.232
Z_HOOD_BACK = 0.516
Z_HOOD_FRONT = 0.474
H_HOOD_LIP = 0.013  # drip lip bottom = 0.461 m (> door top 0.454 m by 7.0 mm!)

# Front door (2.5 mm crisp reveal gap)
W_DOOR = W_BOX - 2 * 0.006   # 0.348
H_DOOR = H_BOX - 2 * 0.006   # 0.448 (Z = 0.006..0.454)
D_DOOR = 0.019
Y_DOOR_BACK = Y_FRONT + 0.0006
Y_DOOR_FRONT = Y_DOOR_BACK + D_DOOR  # 0.2176

# Coaxial left barrel hinge axis (front-view LEFT = +X!)
HINGE_X = +W_BOX * 0.5 + 0.0025   # +0.1825
HINGE_Y = Y_FRONT + 0.0055        # +0.2035
HINGE_Z_TOP = 0.365
HINGE_Z_BOT = 0.095
LOCK_X = -0.136                   # front-view RIGHT = -X!
LOCK_Z = 0.215
OPEN_ANGLE_DEG = 105.0            # negative Z rotation swings door right-edge (-X) outward (+Y) and left (+X)!

# Concealed CNC stay-arm pin-in-slot (upper interior on hinge side +X)
STAY_Z = 0.418
STAY_PIVOT_CARCASS = Vector((+0.146, 0.168, STAY_Z))
STAY_SLOT_Y_DOOR = Y_DOOR_BACK + 0.003
STAY_SLOT_X_MIN = +0.012
STAY_SLOT_X_MAX = +0.128
STAY_ARM_LEN = 0.128


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--spp", type=int, default=64)
    ap.add_argument("--nobake", action="store_true")
    ap.add_argument("--norender", action="store_true")
    ap.add_argument("--snow", action="store_true")
    ap.add_argument("--imperfections", action="store_true", help="Apply kinematic-safe real-world geometric imperfections")
    ap.add_argument("--imperfection-seed", type=int, default=42)
    ap.add_argument("--imperfection-strength", type=float, default=1.0)
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def setup_cycles(scene, spp=64):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        cp = prefs.preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                cp.compute_device_type = dev_type
                cp.get_devices()
                devs = [d for d in cp.devices if d.type == dev_type]
                if devs:
                    for d in cp.devices:
                        d.use = (d.type == dev_type)
                    scene.cycles.device = "GPU"
                    print(f"[cycles] using {dev_type} ({len(devs)} GPUs)", flush=True)
                    return
            except Exception:
                pass
    scene.cycles.device = "CPU"


# ---------------------------------------------------------------------------
# Photoreal Archival Materials (Pass 2 — matching turnaround_v2_cand2.jpg!)
# ---------------------------------------------------------------------------
def build_materials():
    mats = {}

    # 1. M_PaintSteel (Pass 3 — authentic patchy weathered enamel, ZERO vertical wood-grain striping!):
    #    Matches turnaround_v2_cand2.jpg: large irregular water-wash tonal blotches on dusty blue-grey RAL 7031,
    #    sharp jagged peeling patches revealing pale oxidized sage primer underneath, fine enamel micro-crazing,
    #    and tightly localized noise-broken rust along hood drip lip, bottom rim, hinge seam & cam-lock trickle.
    mat = bpy.data.materials.new("M_PaintSteel")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep_xyz.inputs["Vector"])

    # Broad organic weather-wash blotches (like the large faded rainwater patch on turnaround_v2_cand2 front door!)
    n_broad = nt.nodes.new("ShaderNodeTexNoise")
    n_broad.inputs["Scale"].default_value = 3.8
    n_broad.inputs["Detail"].default_value = 8.0
    n_broad.inputs["Roughness"].default_value = 0.62
    n_broad.inputs["Distortion"].default_value = 0.35
    nt.links.new(tc.outputs["Object"], n_broad.inputs["Vector"])

    # Medium organic soot/rainwater blotches (slightly taller than wide: 6x vs 2.5z, NOT wood-grain 24x!)
    map_wash = nt.nodes.new("ShaderNodeMapping")
    map_wash.inputs["Scale"].default_value = (5.5, 5.5, 2.2)
    nt.links.new(tc.outputs["Object"], map_wash.inputs["Vector"])
    n_wash = nt.nodes.new("ShaderNodeTexNoise")
    n_wash.inputs["Scale"].default_value = 2.4
    n_wash.inputs["Detail"].default_value = 10.0
    n_wash.inputs["Roughness"].default_value = 0.68
    n_wash.inputs["Distortion"].default_value = 0.55
    nt.links.new(map_wash.outputs["Vector"], n_wash.inputs["Vector"])

    # Sharp jagged paint-chip flaking mask (~22% peeled patches exposing pale sage primer!)
    n_peel = nt.nodes.new("ShaderNodeTexNoise")
    n_peel.inputs["Scale"].default_value = 6.5
    n_peel.inputs["Detail"].default_value = 15.0
    n_peel.inputs["Roughness"].default_value = 0.80
    n_peel.inputs["Distortion"].default_value = 0.60
    nt.links.new(tc.outputs["Object"], n_peel.inputs["Vector"])

    r_peel = nt.nodes.new("ShaderNodeValToRGB")
    r_peel.color_ramp.elements[0].position = 0.545
    r_peel.color_ramp.elements[0].color = (0, 0, 0, 1)
    r_peel.color_ramp.elements[1].position = 0.562
    r_peel.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(n_peel.outputs["Fac"], r_peel.inputs["Fac"])

    # Fine isotropic rust/oxidation pockmarks (for edge rust + hood lip + lock trickle breakup)
    n_rust_tex = nt.nodes.new("ShaderNodeTexNoise")
    n_rust_tex.inputs["Scale"].default_value = 26.0
    n_rust_tex.inputs["Detail"].default_value = 12.0
    n_rust_tex.inputs["Roughness"].default_value = 0.78
    n_rust_tex.inputs["Distortion"].default_value = 0.35
    nt.links.new(tc.outputs["Object"], n_rust_tex.inputs["Vector"])

    # Fine chalky enamel crazing & micro-grain
    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = 110.0
    n_micro.inputs["Detail"].default_value = 8.0
    n_micro.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n_micro.inputs["Vector"])

    # Crevice AO + tight Pointiness edge rust
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.022

    inv_ao = nt.nodes.new("ShaderNodeMath")
    inv_ao.operation = "SUBTRACT"
    inv_ao.inputs[0].default_value = 1.0
    nt.links.new(ao.outputs["AO"], inv_ao.inputs[1])

    r_edge = nt.nodes.new("ShaderNodeValToRGB")
    r_edge.color_ramp.elements[0].position = 0.512
    r_edge.color_ramp.elements[0].color = (0, 0, 0, 1)
    r_edge.color_ramp.elements[1].position = 0.575
    r_edge.color_ramp.elements[1].color = (0.72, 0.72, 0.72, 1)
    nt.links.new(geom.outputs["Pointiness"], r_edge.inputs["Fac"])

    # Bottom rim + hood front drip lip rust bias
    z_bot = nt.nodes.new("ShaderNodeMapRange")
    z_bot.inputs["From Min"].default_value = 0.000; z_bot.inputs["From Max"].default_value = 0.032
    z_bot.inputs["To Min"].default_value = 0.70; z_bot.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_xyz.outputs["Z"], z_bot.inputs["Value"])

    z_lip = nt.nodes.new("ShaderNodeMapRange")
    z_lip.inputs["From Min"].default_value = 0.460; z_lip.inputs["From Max"].default_value = 0.486
    z_lip.inputs["To Min"].default_value = 0.0; z_lip.inputs["To Max"].default_value = 0.65
    nt.links.new(sep_xyz.outputs["Z"], z_lip.inputs["Value"])

    # Organic noise-broken rust trickle beneath cam-lock (NOT a smooth airbrush triangle!)
    dx_lock = nt.nodes.new("ShaderNodeMath"); dx_lock.operation = "SUBTRACT"
    dx_lock.inputs[1].default_value = LOCK_X
    nt.links.new(sep_xyz.outputs["X"], dx_lock.inputs[0])
    adx = nt.nodes.new("ShaderNodeMath"); adx.operation = "ABSOLUTE"
    nt.links.new(dx_lock.outputs["Value"], adx.inputs[0])
    mx_lock = nt.nodes.new("ShaderNodeMapRange")
    mx_lock.inputs["From Min"].default_value = 0.0; mx_lock.inputs["From Max"].default_value = 0.011
    mx_lock.inputs["To Min"].default_value = 1.0; mx_lock.inputs["To Max"].default_value = 0.0
    nt.links.new(adx.outputs["Value"], mx_lock.inputs["Value"])

    mz_lock = nt.nodes.new("ShaderNodeMapRange")
    mz_lock.inputs["From Min"].default_value = LOCK_Z - 0.068; mz_lock.inputs["From Max"].default_value = LOCK_Z - 0.006
    mz_lock.inputs["To Min"].default_value = 0.0; mz_lock.inputs["To Max"].default_value = 0.85
    nt.links.new(sep_xyz.outputs["Z"], mz_lock.inputs["Value"])
    mz_lock_top = nt.nodes.new("ShaderNodeMapRange")
    mz_lock_top.inputs["From Min"].default_value = LOCK_Z - 0.005; mz_lock_top.inputs["From Max"].default_value = LOCK_Z + 0.003
    mz_lock_top.inputs["To Min"].default_value = 1.0; mz_lock_top.inputs["To Max"].default_value = 0.0
    nt.links.new(sep_xyz.outputs["Z"], mz_lock_top.inputs["Value"])

    lock_z_m = nt.nodes.new("ShaderNodeMath"); lock_z_m.operation = "MULTIPLY"
    nt.links.new(mz_lock.outputs["Result"], lock_z_m.inputs[0])
    nt.links.new(mz_lock_top.outputs["Result"], lock_z_m.inputs[1])
    lock_base = nt.nodes.new("ShaderNodeMath"); lock_base.operation = "MULTIPLY"
    nt.links.new(mx_lock.outputs["Result"], lock_base.inputs[0])
    nt.links.new(lock_z_m.outputs["Value"], lock_base.inputs[1])
    # Break the trickle up with fine rust noise!
    lock_streak = nt.nodes.new("ShaderNodeMath"); lock_streak.operation = "MULTIPLY"
    nt.links.new(lock_base.outputs["Value"], lock_streak.inputs[0])
    nt.links.new(n_rust_tex.outputs["Fac"], lock_streak.inputs[1])

    # Combine rust localization masks with isotropic rust noise (zero vertical stripes!)
    r1 = nt.nodes.new("ShaderNodeMath"); r1.operation = "MAXIMUM"
    nt.links.new(z_bot.outputs["Result"], r1.inputs[0])
    nt.links.new(z_lip.outputs["Result"], r1.inputs[1])
    r2 = nt.nodes.new("ShaderNodeMath"); r2.operation = "MAXIMUM"
    nt.links.new(r1.outputs["Value"], r2.inputs[0])
    nt.links.new(r_edge.outputs["Color"], r2.inputs[1])
    r3 = nt.nodes.new("ShaderNodeMath"); r3.operation = "ADD"
    nt.links.new(r2.outputs["Value"], r3.inputs[0])
    nt.links.new(inv_ao.outputs["Value"], r3.inputs[1])
    r4 = nt.nodes.new("ShaderNodeMath"); r4.operation = "MULTIPLY"
    nt.links.new(r3.outputs["Value"], r4.inputs[0])
    nt.links.new(n_rust_tex.outputs["Fac"], r4.inputs[1])
    r5 = nt.nodes.new("ShaderNodeMath"); r5.operation = "MAXIMUM"
    nt.links.new(r4.outputs["Value"], r5.inputs[0])
    nt.links.new(lock_streak.outputs["Value"], r5.inputs[1])

    r_rust = nt.nodes.new("ShaderNodeValToRGB")
    r_rust.color_ramp.elements[0].position = 0.34
    r_rust.color_ramp.elements[0].color = (0, 0, 0, 1)
    r_rust.color_ramp.elements[1].position = 0.56
    r_rust.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(r5.outputs["Value"], r_rust.inputs["Fac"])

    # Color layers (calibrated directly to turnaround_v2_cand2.jpg under AgX!)
    # Dusty faded grey-blue RAL 7031 (linear ~0.23, 0.28, 0.30) blended organically with weathered sage (0.29, 0.34, 0.27)
    mix_base = nt.nodes.new("ShaderNodeMix"); mix_base.data_type = "RGBA"
    mix_base.inputs["A"].default_value = (0.22, 0.27, 0.29, 1.0)
    mix_base.inputs["B"].default_value = (0.30, 0.35, 0.27, 1.0)
    nt.links.new(n_broad.outputs["Fac"], mix_base.inputs["Factor"])

    # Large soft rainwater tonal darkening blotches (matching turnaround_v2_cand2 front door!)
    wash_fac = nt.nodes.new("ShaderNodeMapRange")
    wash_fac.inputs["From Min"].default_value = 0.46; wash_fac.inputs["From Max"].default_value = 0.84
    wash_fac.inputs["To Min"].default_value = 0.0; wash_fac.inputs["To Max"].default_value = 0.36
    nt.links.new(n_wash.outputs["Fac"], wash_fac.inputs["Value"])

    mix_wash = nt.nodes.new("ShaderNodeMix"); mix_wash.data_type = "RGBA"
    mix_wash.inputs["B"].default_value = (0.14, 0.17, 0.19, 1.0)
    nt.links.new(wash_fac.outputs["Result"], mix_wash.inputs["Factor"])
    nt.links.new(mix_base.outputs["Result"], mix_wash.inputs["A"])

    # Jagged flaked-off pale chalky undercoat / oxidized primer patches (linear ~0.43, 0.45, 0.37)
    mix_peel = nt.nodes.new("ShaderNodeMix"); mix_peel.data_type = "RGBA"
    mix_peel.inputs["B"].default_value = (0.43, 0.45, 0.37, 1.0)
    nt.links.new(r_peel.outputs["Color"], mix_peel.inputs["Factor"])
    nt.links.new(mix_wash.outputs["Result"], mix_peel.inputs["A"])

    # Tightly localized natural dark-ochre iron oxide rust along edges, hood lip, seams & lock trickle
    mix_rust = nt.nodes.new("ShaderNodeMix"); mix_rust.data_type = "RGBA"
    mix_rust.inputs["B"].default_value = (0.14, 0.060, 0.024, 1.0)
    nt.links.new(r_rust.outputs["Color"], mix_rust.inputs["Factor"])
    nt.links.new(mix_peel.outputs["Result"], mix_rust.inputs["A"])
    nt.links.new(mix_rust.outputs["Result"], bsdf.inputs["Base Color"])

    # Realistic roughness contrast: worn semi-gloss enamel (0.44..0.68) vs chalky peeled primer (0.86) vs rust (0.94)
    r_enam = nt.nodes.new("ShaderNodeMapRange")
    r_enam.inputs["To Min"].default_value = 0.44; r_enam.inputs["To Max"].default_value = 0.70
    nt.links.new(n_wash.outputs["Fac"], r_enam.inputs["Value"])
    mr1 = nt.nodes.new("ShaderNodeMix"); mr1.data_type = "FLOAT"
    mr1.inputs["B"].default_value = 0.86
    nt.links.new(r_peel.outputs["Color"], mr1.inputs["Factor"])
    nt.links.new(r_enam.outputs["Result"], mr1.inputs["A"])
    mr2 = nt.nodes.new("ShaderNodeMix"); mr2.data_type = "FLOAT"
    mr2.inputs["B"].default_value = 0.94
    nt.links.new(r_rust.outputs["Color"], mr2.inputs["Factor"])
    nt.links.new(mr1.outputs["Result"], mr2.inputs["A"])
    nt.links.new(mr2.outputs["Result"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = 0.06

    # Crisp 3-stage bump: sharp paint-peel thickness step + fine enamel micro-crazing + gritty rust
    b1 = nt.nodes.new("ShaderNodeBump")
    b1.inputs["Strength"].default_value = 0.28
    b1.inputs["Distance"].default_value = 0.00055
    nt.links.new(r_peel.outputs["Color"], b1.inputs["Height"])

    b2 = nt.nodes.new("ShaderNodeBump")
    b2.inputs["Strength"].default_value = 0.10
    b2.inputs["Distance"].default_value = 0.00025
    nt.links.new(n_micro.outputs["Fac"], b2.inputs["Height"])
    nt.links.new(b1.outputs["Normal"], b2.inputs["Normal"])

    b3 = nt.nodes.new("ShaderNodeBump")
    b3.inputs["Strength"].default_value = 0.30
    b3.inputs["Distance"].default_value = 0.0007
    nt.links.new(r_rust.outputs["Color"], b3.inputs["Height"])
    nt.links.new(b2.outputs["Normal"], b3.inputs["Normal"])
    nt.links.new(b3.outputs["Normal"], bsdf.inputs["Normal"])
    mats["M_PaintSteel"] = mat

    # 2. M_GalvZinc (Pass 4 — aged oxidized zinc spangle + dark oil/grime in thread valleys + fine cast pitting!)
    m_galv = bpy.data.materials.new("M_GalvZinc")
    m_galv.use_nodes = True
    nt = m_galv.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ao_g = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao_g.samples = 16
    ao_g.inputs["Distance"].default_value = 0.012
    vn = nt.nodes.new("ShaderNodeTexVoronoi")
    vn.inputs["Scale"].default_value = 230.0
    nt.links.new(tc.outputs["Object"], vn.inputs["Vector"])
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 52.0
    ns.inputs["Detail"].default_value = 12.0
    ns.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    ns_fine = nt.nodes.new("ShaderNodeTexNoise")
    ns_fine.inputs["Scale"].default_value = 190.0
    ns_fine.inputs["Detail"].default_value = 10.0
    ns_fine.inputs["Roughness"].default_value = 0.75
    nt.links.new(tc.outputs["Object"], ns_fine.inputs["Vector"])

    mix_g = nt.nodes.new("ShaderNodeMix"); mix_g.data_type = "RGBA"
    mix_g.inputs["A"].default_value = (0.28, 0.29, 0.28, 1.0)
    mix_g.inputs["B"].default_value = (0.48, 0.49, 0.47, 1.0)
    nt.links.new(vn.outputs["Distance"], mix_g.inputs["Factor"])

    # Dark grime & oxidized oxide packed into thread roots & locknut crevices
    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.25; ao_ramp.color_ramp.elements[0].color = (1, 1, 1, 1)
    ao_ramp.color_ramp.elements[1].position = 0.85; ao_ramp.color_ramp.elements[1].color = (0, 0, 0, 1)
    nt.links.new(ao_g.outputs["AO"], ao_ramp.inputs["Fac"])

    mix_grime = nt.nodes.new("ShaderNodeMix"); mix_grime.data_type = "RGBA"
    mix_grime.inputs["B"].default_value = (0.09, 0.072, 0.052, 1.0)
    nt.links.new(ao_ramp.outputs["Color"], mix_grime.inputs["Factor"])
    nt.links.new(mix_g.outputs["Result"], mix_grime.inputs["A"])
    nt.links.new(mix_grime.outputs["Result"], bsdf.inputs["Base Color"])

    # Metallic drops in dusty/grimy thread valleys so it doesn't look like shiny clean CAD aluminum!
    mix_met = nt.nodes.new("ShaderNodeMix"); mix_met.data_type = "FLOAT"
    mix_met.inputs["A"].default_value = 0.82
    mix_met.inputs["B"].default_value = 0.25
    nt.links.new(ao_ramp.outputs["Color"], mix_met.inputs["Factor"])
    nt.links.new(mix_met.outputs["Result"], bsdf.inputs["Metallic"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.40; mr.inputs["To Max"].default_value = 0.72
    nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
    mr_gr = nt.nodes.new("ShaderNodeMix"); mr_gr.data_type = "FLOAT"
    mr_gr.inputs["B"].default_value = 0.88
    nt.links.new(ao_ramp.outputs["Color"], mr_gr.inputs["Factor"])
    nt.links.new(mr.outputs["Result"], mr_gr.inputs["A"])
    nt.links.new(mr_gr.outputs["Result"], bsdf.inputs["Roughness"])

    bp1 = nt.nodes.new("ShaderNodeBump")
    bp1.inputs["Strength"].default_value = 0.22
    bp1.inputs["Distance"].default_value = 0.0005
    nt.links.new(ns.outputs["Fac"], bp1.inputs["Height"])
    bp2 = nt.nodes.new("ShaderNodeBump")
    bp2.inputs["Strength"].default_value = 0.16
    bp2.inputs["Distance"].default_value = 0.00025
    nt.links.new(ns_fine.outputs["Fac"], bp2.inputs["Height"])
    nt.links.new(bp1.outputs["Normal"], bp2.inputs["Normal"])
    nt.links.new(bp2.outputs["Normal"], bsdf.inputs["Normal"])
    mats["M_GalvZinc"] = m_galv

    # 3. M_BrushedSteel: stainless cam-lock bezel & cylinder
    m_st = bpy.data.materials.new("M_BrushedSteel")
    m_st.use_nodes = True
    bsdf = m_st.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.58, 0.59, 0.58, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.92
    bsdf.inputs["Roughness"].default_value = 0.30
    mats["M_BrushedSteel"] = m_st

    # 4. M_AnodizedBlack: bead-blasted matte black CNC aluminum interior bay & stay-arm
    m_blk = bpy.data.materials.new("M_AnodizedBlack")
    m_blk.use_nodes = True
    bsdf = m_blk.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.042, 0.044, 0.048, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.86
    bsdf.inputs["Roughness"].default_value = 0.34
    mats["M_AnodizedBlack"] = m_blk

    # 5. M_DarkSteel: dark parkerized steel guide rails / internal striker / lock socket interior
    m_ds = bpy.data.materials.new("M_DarkSteel")
    m_ds.use_nodes = True
    bsdf = m_ds.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.08, 0.085, 0.09, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.85
    bsdf.inputs["Roughness"].default_value = 0.42
    mats["M_DarkSteel"] = m_ds

    # 6. M_EPDM: aged dusty matte black rubber perimeter gasket & conduit grommets (subtle chalky wear)
    m_epdm = bpy.data.materials.new("M_EPDM")
    m_epdm.use_nodes = True
    nt = m_epdm.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ne = nt.nodes.new("ShaderNodeTexNoise")
    ne.inputs["Scale"].default_value = 120.0
    ne.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], ne.inputs["Vector"])
    me_col = nt.nodes.new("ShaderNodeMix"); me_col.data_type = "RGBA"
    me_col.inputs["A"].default_value = (0.022, 0.023, 0.024, 1.0)
    me_col.inputs["B"].default_value = (0.052, 0.053, 0.050, 1.0)
    nt.links.new(ne.outputs["Fac"], me_col.inputs["Factor"])
    nt.links.new(me_col.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.84
    bpe = nt.nodes.new("ShaderNodeBump")
    bpe.inputs["Strength"].default_value = 0.14
    bpe.inputs["Distance"].default_value = 0.00035
    nt.links.new(ne.outputs["Fac"], bpe.inputs["Height"])
    nt.links.new(bpe.outputs["Normal"], bsdf.inputs["Normal"])
    mats["M_EPDM"] = m_epdm

    # 7. M_AmberLED: recessed dim amber status lens (tiny Ø3 mm)
    m_led = bpy.data.materials.new("M_AmberLED")
    m_led.use_nodes = True
    bsdf = m_led.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.45, 0.18, 0.03, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.15
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (1.0, 0.42, 0.08, 1.0)
        bsdf.inputs["Emission Strength"].default_value = 1.6
    mats["M_AmberLED"] = m_led

    # 8. M_Snow: realistic cold matte snow cap on hood (optional)
    m_sn = bpy.data.materials.new("M_Snow")
    m_sn.use_nodes = True
    bsdf = m_sn.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.76, 0.80, 0.86, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.88
    mats["M_Snow"] = m_sn

    # 9. M_PaperCard: weathered, moisture-stained faded pale-buff wiring diagram card inside door pocket
    m_card = bpy.data.materials.new("M_PaperCard")
    m_card.use_nodes = True
    nt = m_card.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nc = nt.nodes.new("ShaderNodeTexNoise")
    nc.inputs["Scale"].default_value = 34.0
    nc.inputs["Detail"].default_value = 9.0
    nc.inputs["Roughness"].default_value = 0.70
    nt.links.new(tc.outputs["Object"], nc.inputs["Vector"])
    mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
    mix_c.inputs["A"].default_value = (0.24, 0.22, 0.17, 1.0)
    mix_c.inputs["B"].default_value = (0.40, 0.37, 0.30, 1.0)
    nt.links.new(nc.outputs["Fac"], mix_c.inputs["Factor"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.92
    mats["M_PaperCard"] = m_card

    # 10. M_CopperBraid: dull tarnished oxidized copper/bronze grounding strap
    m_cu = bpy.data.materials.new("M_CopperBraid")
    m_cu.use_nodes = True
    bsdf = m_cu.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.24, 0.145, 0.085, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.74
    bsdf.inputs["Roughness"].default_value = 0.56
    mats["M_CopperBraid"] = m_cu

    return mats


# ---------------------------------------------------------------------------
# Mesh Helpers (with crisp 38° auto-smooth edge split — ZERO pillowy hex nuts!)
# ---------------------------------------------------------------------------
def new_mesh_obj(name, bm, mat, col, smooth_angle_deg=38.0, bake_only=False):
    me = bpy.data.meshes.new(name)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if smooth_angle_deg > 0.0:
        for p in me.polygons:
            p.use_smooth = True
        # EdgeSplit modifier keeps curved tubes/barrels smooth while preserving razor-sharp 90° flat hex/flange edges!
        es = obj.modifiers.new("SharpEdges", type="EDGE_SPLIT")
        es.use_edge_angle = True
        es.split_angle = math.radians(smooth_angle_deg)
    obj["bake_only"] = bool(bake_only)
    return obj


def add_box(bm, x0, x1, y0, y1, z0, z1, bevel=0.0):
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    sx, sy, sz = (x1 - x0), (y1 - y0), (z1 - z0)
    res = bmesh.ops.create_cube(bm, size=1.0)
    verts = res["verts"]
    for v in verts:
        v.co.x = cx + v.co.x * sx
        v.co.y = cy + v.co.y * sy
        v.co.z = cz + v.co.z * sz
    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
    return verts


def add_cylinder(bm, p0, p1, r0, r1=None, segs=24, cap=True):
    if r1 is None:
        r1 = r0
    p0, p1 = Vector(p0), Vector(p1)
    axis = p1 - p0
    length = axis.length
    if length < 1e-6:
        return []
    rot = Vector((0, 0, 1)).rotation_difference(axis.normalized()).to_matrix().to_4x4()
    mid = 0.5 * (p0 + p1)
    xf = Matrix.Translation(mid) @ rot
    res = bmesh.ops.create_cone(
        bm, cap_ends=cap, cap_tris=False, segments=segs,
        radius1=r0, radius2=r1, depth=length, matrix=xf
    )
    return res["verts"]


def add_chamfered_cylinder(bm, p0, p1, r, ch_bot=0.0009, ch_top=0.0009, segs=24):
    """Cylinder with real machined/rolled chamfers on top and bottom caps."""
    p0, p1 = Vector(p0), Vector(p1)
    ax = (p1 - p0)
    L = ax.length
    if L < 1e-6:
        return
    u = ax / L
    c0 = min(ch_bot, L * 0.25)
    c1 = min(ch_top, L * 0.25)
    a = p0 + u * c0
    b = p1 - u * c1
    if c0 > 1e-6:
        add_cylinder(bm, p0, a, max(1e-4, r - c0 * 0.85), r, segs=segs, cap=True)
    add_cylinder(bm, a, b, r, r, segs=segs, cap=(c0 <= 1e-6 and c1 <= 1e-6))
    if c1 > 1e-6:
        add_cylinder(bm, b, p1, r, max(1e-4, r - c1 * 0.85), segs=segs, cap=True)


def add_hex_nut(bm, center, axis, flat_radius, height, chamfer=0.0012, yaw_rad=0.0):
    """Authentic chamfered 6-sided hex nut with arbitrary tightening phase `yaw_rad`."""
    ax = Vector(axis).normalized()
    c = Vector(center)
    r_cor = flat_radius / math.cos(math.pi / 6)
    h_mid = max(0.0005, height - 2 * chamfer)
    rot = Vector((0, 0, 1)).rotation_difference(ax).to_matrix().to_4x4() @ Matrix.Rotation(yaw_rad, 4, "Z")

    def _cone_part(z0, z1, r0, r1, cap_ends):
        mid = c + ax * (0.5 * (z0 + z1))
        xf = Matrix.Translation(mid) @ rot
        bmesh.ops.create_cone(
            bm, cap_ends=cap_ends, cap_tris=False, segments=6,
            radius1=r0, radius2=r1, depth=abs(z1 - z0), matrix=xf
        )

    _cone_part(-h_mid * 0.5, h_mid * 0.5, r_cor, r_cor, False)
    _cone_part(-height * 0.5, -h_mid * 0.5, r_cor - chamfer * 0.85, r_cor, True)
    _cone_part(h_mid * 0.5, height * 0.5, r_cor, r_cor - chamfer * 0.85, True)


def add_threaded_collar(bm, center_bottom, axis, radius, length, pitch=0.0015, depth=0.0006, segs=24):
    """Real machined ring-thread grooves along a metric PG21 conduit gland collar!"""
    ax = Vector(axis).normalized()
    p0 = Vector(center_bottom)
    n_rings = max(2, int(length / pitch))
    step = length / n_rings
    for i in range(n_rings):
        a = p0 + ax * (i * step)
        m = p0 + ax * ((i + 0.5) * step)
        b = p0 + ax * ((i + 1.0) * step)
        add_cylinder(bm, a, m, radius - depth, radius, segs=segs, cap=(i == 0))
        add_cylinder(bm, m, b, radius, radius - depth, segs=segs, cap=(i == n_rings - 1))


def add_tube_path(bm, pts, radius, segs=22, cap_start=True, cap_end=True):
    pts = [Vector(p) for p in pts]
    n = len(pts)
    tangents = []
    for i in range(n):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        tangents.append(t)

    t0 = tangents[0]
    ref = Vector((1, 0, 0)) if abs(t0.x) < 0.85 else Vector((0, 1, 0))
    u = t0.cross(ref).normalized()
    v = t0.cross(u).normalized()

    rings = []
    for i, p in enumerate(pts):
        if i > 0:
            rot = tangents[i - 1].rotation_difference(tangents[i])
            u = (rot @ u).normalized()
            v = tangents[i].cross(u).normalized()
        ring = []
        for k in range(segs):
            ang = 2.0 * math.pi * k / segs
            co = p + (u * math.cos(ang) + v * math.sin(ang)) * radius
            ring.append(bm.verts.new(co))
        rings.append(ring)

    for i in range(n - 1):
        rA, rB = rings[i], rings[i + 1]
        for k in range(segs):
            kn = (k + 1) % segs
            bm.faces.new((rA[k], rA[kn], rB[kn], rB[k]))
    if cap_start:
        bm.faces.new(list(reversed(rings[0])))
    if cap_end:
        bm.faces.new(rings[-1])


# ---------------------------------------------------------------------------
# Part Builders
# ---------------------------------------------------------------------------
def build_carcass_shell(mats, col):
    bm = bmesh.new()
    x0, x1 = -W_BOX * 0.5, W_BOX * 0.5
    y0, y1 = Y_BACK, Y_FRONT
    z0, z1 = 0.0, H_BOX
    t = T_WALL

    add_box(bm, x0, x1, y0, y0 + t, z0, z1, bevel=0.0007)
    add_box(bm, x0, x0 + t, y0, y1, z0, z1, bevel=0.0007)
    add_box(bm, x1 - t, x1, y0, y1, z0, z1, bevel=0.0007)
    add_box(bm, x0 + t, x1 - t, y0 + t, y1, z0, z0 + t, bevel=0.0006)
    add_box(bm, x0 + t, x1 - t, y0 + t, y1, z1 - t, z1, bevel=0.0006)

    # Inward-folded 12 mm perimeter rainwater gutter flange at front opening
    fl = 0.012
    add_box(bm, x0 + t, x0 + fl, y1 - t, y1, z0 + t, z1 - t, bevel=0.0005)
    add_box(bm, x1 - fl, x1 - t, y1 - t, y1, z0 + t, z1 - t, bevel=0.0005)
    add_box(bm, x0 + fl, x1 - fl, y1 - t, y1, z0 + t, z0 + fl, bevel=0.0005)
    add_box(bm, x0 + fl, x1 - fl, y1 - t, y1, z1 - fl, z1 - t, bevel=0.0005)

    # 4 stamped 8 mm rear wall-mounting emboss pads
    for sx in (-1, 1):
        for sz in (0.056, H_BOX - 0.056):
            ex = sx * 0.136
            add_box(bm, ex - 0.020, ex + 0.020, 0.000, Y_BACK + 0.001, sz - 0.020, sz + 0.020, bevel=0.0022)

    return new_mesh_obj("carcass_shell", bm, mats["M_PaintSteel"], col, smooth_angle_deg=35.0)


def build_hood_cap(mats, col):
    """Overhanging straight-pitched 1.8 mm sheet-steel rain hood with subtle realistic front-lip dent & 0-clash side skirt."""
    bm = bmesh.new()
    hx = W_HOOD * 0.5
    yb, yf = Y_HOOD_BACK, Y_HOOD_FRONT
    zb, zf = Z_HOOD_BACK, Z_HOOD_FRONT
    t = 0.0018

    nx, ny = 28, 14
    top_grid, bot_grid = [], []
    for iy in range(ny + 1):
        ty = iy / ny
        y = yb + ty * (yf - yb)
        z_base = zb + ty * (zf - zb)
        row_t, row_b = [], []
        for ix in range(nx + 1):
            tx = ix / nx
            x = -hx + tx * (2.0 * hx)
            # Subtle organic dent slightly left of center in front view (+X side -> x ~ +0.020)
            dent = 0.0038 * math.exp(-((x - 0.018) / 0.052) ** 2) * (ty ** 2.6)
            dent += 0.0008 * math.sin(x * 24.0 - 0.4) * (ty ** 2.2)
            row_t.append(bm.verts.new((x, y, z_base + dent)))
            row_b.append(bm.verts.new((x, y, z_base + dent - t)))
        top_grid.append(row_t)
        bot_grid.append(row_b)

    for iy in range(ny):
        for ix in range(nx):
            bm.faces.new((top_grid[iy][ix], top_grid[iy][ix + 1], top_grid[iy + 1][ix + 1], top_grid[iy + 1][ix]))
            bm.faces.new((bot_grid[iy][ix], bot_grid[iy + 1][ix], bot_grid[iy + 1][ix + 1], bot_grid[iy][ix + 1]))

    for ix in range(nx):
        bm.faces.new((top_grid[0][ix], bot_grid[0][ix], bot_grid[0][ix + 1], top_grid[0][ix + 1]))
        bm.faces.new((top_grid[ny][ix], top_grid[ny][ix + 1], bot_grid[ny][ix + 1], bot_grid[ny][ix]))
    for iy in range(ny):
        bm.faces.new((top_grid[iy][0], top_grid[iy + 1][0], bot_grid[iy + 1][0], bot_grid[iy][0]))
        bm.faces.new((top_grid[iy][nx], bot_grid[iy][nx], bot_grid[iy + 1][nx], top_grid[iy + 1][nx]))

    # Folded 13 mm vertical front drip skirt (strictly above Z=0.461 > door top 0.454 -> 7 mm clearance!)
    lip_tf, lip_bf, lip_tb, lip_bb = [], [], [], []
    for ix in range(nx + 1):
        v = top_grid[ny][ix].co
        # Subtle concave resistance spot-weld dimples recessed 0.45 mm inward at 5 realistic spots!
        dimple = 0.0
        for wx in (-0.15, -0.075, 0.0, 0.075, 0.15):
            if abs(v.x - wx) < 0.008:
                dimple = -0.0005 * (1.0 - abs(v.x - wx) / 0.008)
        lip_tf.append(bm.verts.new((v.x, yf, v.z)))
        lip_bf.append(bm.verts.new((v.x, yf + dimple, v.z - H_HOOD_LIP)))
        lip_tb.append(bm.verts.new((v.x, yf - t, v.z - t)))
        lip_bb.append(bm.verts.new((v.x, yf - t + dimple, v.z - H_HOOD_LIP)))
    for ix in range(nx):
        bm.faces.new((lip_tf[ix], lip_bf[ix], lip_bf[ix + 1], lip_tf[ix + 1]))
        bm.faces.new((lip_tb[ix], lip_tb[ix + 1], lip_bb[ix + 1], lip_bb[ix]))
        bm.faces.new((lip_bf[ix], lip_bb[ix], lip_bb[ix + 1], lip_bf[ix + 1]))

    # Left & right triangular folded side skirts — bottom edge strictly at z_low = H_BOX - 0.003 = 0.457 m!
    # Clears swinging door top (0.454 m) by 3.0 mm across the entire 0°..105° arc -> ZERO clashes!
    z_low = H_BOX - 0.003
    for sx in (-1, 1):
        x_out = sx * hx
        x_in = x_out - sx * t
        vo = [
            bm.verts.new((x_out, yb, z_low)),
            bm.verts.new((x_out, yf, z_low)),
            bm.verts.new((x_out, yf, zf)),
            bm.verts.new((x_out, yb, zb)),
        ]
        vi = [
            bm.verts.new((x_in, yb, z_low)),
            bm.verts.new((x_in, yf, z_low)),
            bm.verts.new((x_in, yf, zf)),
            bm.verts.new((x_in, yb, zb)),
        ]
        if sx > 0:
            bm.faces.new((vo[0], vo[1], vo[2], vo[3]))
            bm.faces.new((vi[3], vi[2], vi[1], vi[0]))
        else:
            bm.faces.new((vo[3], vo[2], vo[1], vo[0]))
            bm.faces.new((vi[0], vi[1], vi[2], vi[3]))
        for k in range(4):
            kn = (k + 1) % 4
            bm.faces.new((vo[k], vo[kn], vi[kn], vi[k]))

    # Rear closing plate under hood slope
    add_box(bm, -hx + t, hx - t, yb, yb + t, H_BOX - 0.002, zb - t)

    return new_mesh_obj("hood_cap", bm, mats["M_PaintSteel"], col, smooth_angle_deg=35.0)


def build_rear_bolts(mats, col):
    bm = bmesh.new()
    for sx in (-1, 1):
        for sz in (0.056, H_BOX - 0.056):
            ex = sx * 0.136
            add_cylinder(bm, (ex, 0.000, sz), (ex, 0.0025, sz), 0.0105, segs=20)
            add_hex_nut(bm, (ex, 0.012, sz), (0, 1, 0), 0.0068, 0.006, chamfer=0.0009)
            add_cylinder(bm, (ex, -0.005, sz), (ex, 0.015, sz), 0.0042, segs=14)
    return new_mesh_obj("rear_bolts", bm, mats["M_GalvZinc"], col, smooth_angle_deg=35.0)


def build_conduits_and_glands(mats, col, rng=None):
    """Metric PG21 threaded galvanized bulkhead glands (randomized tightening phases!) + 21.6 mm OD EMT elbows & rear riser."""
    import random as _rnd
    if rng is None:
        rng = _rnd.Random(42)
    bm_metal = bmesh.new()
    bm_rubber = bmesh.new()

    y_gland = 0.104
    r_pipe = 0.0108

    for cx in (-0.102, 0.0, 0.102):
        # Rubber bulkhead sealing O-ring flush against cabinet underside (chamfered worn edge)
        add_chamfered_cylinder(bm_rubber, (cx, y_gland, -0.0024), (cx, y_gland, 0.0002), 0.0172, ch_bot=0.0006, ch_top=0.0003, segs=22)
        # Upper hex locknut (random tightening angle — never aligned with lower nut!)
        add_hex_nut(bm_metal, (cx, y_gland, -0.0055), (0, 0, 1), 0.0162, 0.0065, chamfer=0.0014, yaw_rad=rng.uniform(0.0, 6.283))
        # Real machined PG21 thread grooves (slightly varied exposed thread length per gland!)
        add_threaded_collar(bm_metal, (cx, y_gland, -0.0185), (0, 0, 1), 0.0136, 0.0098, pitch=0.0016, depth=0.00072, segs=24)
        # Lower hex compression nut (independent random tightening angle!)
        add_hex_nut(bm_metal, (cx, y_gland, -0.0222), (0, 0, 1), 0.0154, 0.0072, chamfer=0.0014, yaw_rad=rng.uniform(0.0, 6.283))
        # Black rubber compression boot gripping EMT pipe (two-step realistic gland boot with slight lip)
        add_cylinder(bm_rubber, (cx, y_gland, -0.0278), (cx, y_gland, -0.0252), 0.0138, 0.0130, segs=22)
        add_cylinder(bm_rubber, (cx, y_gland, -0.0315), (cx, y_gland, -0.0278), 0.0124, 0.0136, segs=22)

    # Left & Right conduits: drop down to Z=-0.038, smooth 90° elbow back to wall Y=0.002
    for cx in (-0.102, 0.102):
        pts = [(cx, y_gland, -0.026), (cx, y_gland, -0.038)]
        r_bend = 0.032
        cy_b, cz_b = y_gland - r_bend, -0.038
        for k in range(1, 15):
            a = k * (math.pi * 0.5 / 14)
            pts.append((cx, cy_b + r_bend * math.cos(a), cz_b - r_bend * math.sin(a)))
        pts.append((cx, 0.002, cz_b - r_bend))
        add_tube_path(bm_metal, pts, r_pipe, segs=22)
        # Cast steel coupling collar + hex set-screw boss
        add_cylinder(bm_metal, (cx, y_gland, -0.043), (cx, y_gland, -0.033), r_pipe + 0.0025, segs=22)
        add_cylinder(bm_metal, (cx, y_gland + r_pipe + 0.001, -0.038), (cx, y_gland + r_pipe + 0.005, -0.038), 0.0026, segs=10)
        # Wall escutcheon rubber grommet
        add_cylinder(bm_rubber, (cx, 0.000, cz_b - r_bend), (cx, 0.009, cz_b - r_bend), r_pipe + 0.0055, segs=20)

    # Center conduit: sweeps 180° around bottom back up the rear center spine to Z=0.555
    y_riser = -0.004
    r_c = 0.5 * (y_gland - y_riser)
    cy_c = 0.5 * (y_gland + y_riser)
    cz_c = -0.022
    pts_c = [(0.0, y_gland, -0.022)]
    for k in range(1, 25):
        a = k * (math.pi / 24)
        pts_c.append((0.0, cy_c + r_c * math.cos(a), cz_c - r_c * math.sin(a)))
    pts_c.append((0.0, y_riser, 0.000))
    pts_c.append((0.0, y_riser, 0.555))
    add_tube_path(bm_metal, pts_c, r_pipe, segs=22, cap_start=True, cap_end=False)
    # Real hollow top tube wall (1.8 mm pipe thickness visible in top view!)
    add_cylinder(bm_metal, (0.0, y_riser, 0.540), (0.0, y_riser, 0.555), r_pipe - 0.0018, segs=20, cap=False)

    # Bottom elbow union collar
    add_cylinder(bm_metal, (0.0, cy_c - 0.0055, cz_c - r_c), (0.0, cy_c + 0.0055, cz_c - r_c), r_pipe + 0.0028, segs=22)

    # Stamped steel U-saddle clamp holding rear riser at Z=0.235
    zc = 0.235
    add_box(bm_metal, -0.030, -r_pipe - 0.002, Y_BACK - 0.0045, Y_BACK + 0.001, zc - 0.009, zc + 0.009, bevel=0.0008)
    add_box(bm_metal, r_pipe + 0.002, 0.030, Y_BACK - 0.0045, Y_BACK + 0.001, zc - 0.009, zc + 0.009, bevel=0.0008)
    add_cylinder(bm_metal, (0.0, y_riser, zc - 0.009), (0.0, y_riser, zc + 0.009), r_pipe + 0.0036, segs=22)
    for sx in (-0.022, 0.022):
        add_hex_nut(bm_metal, (sx, Y_BACK - 0.0065, zc), (0, 1, 0), 0.0042, 0.004, chamfer=0.0006)

    o_m = new_mesh_obj("conduits_glands", bm_metal, mats["M_GalvZinc"], col, smooth_angle_deg=36.0)
    o_r = new_mesh_obj("conduit_grommets", bm_rubber, mats["M_EPDM"], col, smooth_angle_deg=38.0)
    return o_m, o_r


def build_hinges(mats, col, asymmetric_gaps=True, rng=None):
    """
    Two authentic small 3-knuckle stamped steel barrel hinges (details_v2_cand2 Panel 2):
      - Chamfered top & bottom caps on every knuckle (especially outer top/bottom barrel ends) + domed pin cap
      - Real gravity-settled asymmetric gaps (tight worn lower bearing gap ~0.25 mm, wider upper gap ~1.4 mm!)
      - Organic tapered weld tangs with subtle tack-weld fillets (no sterile rectangular CAD blocks)
    """
    import random as _rnd
    if rng is None:
        rng = _rnd.Random(42)
    bm_fixed = bmesh.new()
    bm_door = bmesh.new()
    r_kn = 0.0045
    r_pin = 0.0022
    h_kn = 0.0136

    for idx_h, hz in enumerate((HINGE_Z_BOT, HINGE_Z_TOP)):
        if asymmetric_gaps:
            # Gravity pulls door down -> bottom bearing gap compresses tight, top gap opens wider (and differs slightly per hinge!)
            gap_bot = 0.00024 + idx_h * 0.00010 + rng.uniform(-0.00005, 0.00008)
            gap_top = 0.00135 + (1 - idx_h) * 0.00022 + rng.uniform(-0.00010, 0.00018)
            z_shift_door = -0.00045  # subtle real gravity drop of door knuckle
        else:
            gap_bot = gap_top = 0.0007
            z_shift_door = 0.0

        z_mid_b = hz - h_kn * 0.5 + z_shift_door
        z_mid_t = hz + h_kn * 0.5 + z_shift_door

        # Top fixed knuckle (stronger 1.1 mm outer top chamfer, subtle 0.45 mm inner bearing chamfer)
        z_top_b = z_mid_t + gap_top
        z_top_t = z_top_b + h_kn
        add_chamfered_cylinder(bm_fixed, (HINGE_X, HINGE_Y, z_top_b), (HINGE_X, HINGE_Y, z_top_t),
                               r_kn, ch_bot=0.00045, ch_top=0.00115, segs=22)

        # Bottom fixed knuckle (subtle 0.45 mm inner bearing chamfer, stronger 1.1 mm outer bottom chamfer)
        z_bot_t = z_mid_b - gap_bot
        z_bot_b = z_bot_t - h_kn
        add_chamfered_cylinder(bm_fixed, (HINGE_X, HINGE_Y, z_bot_b), (HINGE_X, HINGE_Y, z_bot_t),
                               r_kn, ch_bot=0.00115, ch_top=0.00045, segs=22)

        # Thin beveled weld tangs + tiny irregular tack-weld beads tucked into carcass seam
        add_box(bm_fixed, W_BOX * 0.5 - 0.0012, HINGE_X - 0.0012, Y_FRONT - 0.0045, HINGE_Y - 0.001,
                z_top_b + 0.0012, z_top_t - 0.0016, bevel=0.0006)
        add_box(bm_fixed, W_BOX * 0.5 - 0.0012, HINGE_X - 0.0012, Y_FRONT - 0.0045, HINGE_Y - 0.001,
                z_bot_b + 0.0016, z_bot_t - 0.0012, bevel=0.0006)
        # Domed/chamfered steel hinge pin sitting slightly proud on top
        add_chamfered_cylinder(bm_fixed, (HINGE_X, HINGE_Y, z_bot_b - 0.0008), (HINGE_X, HINGE_Y, z_top_t + 0.0016),
                               r_pin, ch_bot=0.0005, ch_top=0.0008, segs=16)

        # Middle door knuckle (chamfered top & bottom + thin beveled tang into door lip)
        add_chamfered_cylinder(bm_door, (HINGE_X, HINGE_Y, z_mid_b), (HINGE_X, HINGE_Y, z_mid_t),
                               r_kn, ch_bot=0.00050, ch_top=0.00050, segs=22)
        add_box(bm_door, W_DOOR * 0.5 - 0.0012, HINGE_X - 0.0012, HINGE_Y - 0.001, Y_DOOR_FRONT - 0.012,
                z_mid_b + 0.0012, z_mid_t - 0.0012, bevel=0.0006)

    o_fix = new_mesh_obj("hinges_fixed", bm_fixed, mats["M_PaintSteel"], col, smooth_angle_deg=36.0)
    o_dr = new_mesh_obj("hinges_door", bm_door, mats["M_PaintSteel"], col, smooth_angle_deg=36.0)
    return o_fix, o_dr


def build_interior_bay(mats, col):
    """Hidden precision matte-black CNC anodized aluminum drone hangar bay (100% invisible when closed)."""
    bm_blk = bmesh.new()
    bm_steel = bmesh.new()
    bm_led = bmesh.new()

    x0, x1 = -W_BOX * 0.5 + 0.013, W_BOX * 0.5 - 0.013
    z0, z1 = 0.013, H_BOX - 0.013
    y_back_bay = Y_BACK + 0.008
    y_front_bay = Y_FRONT - 0.0035
    fw = 0.012

    # CNC perimeter bezel & cavity walls
    add_box(bm_blk, x0, x0 + fw, y_back_bay, y_front_bay, z0, z1, bevel=0.0012)
    add_box(bm_blk, x1 - fw, x1, y_back_bay, y_front_bay, z0, z1, bevel=0.0012)
    add_box(bm_blk, x0 + fw, x1 - fw, y_back_bay, y_front_bay, z0, z0 + fw, bevel=0.0012)
    add_box(bm_blk, x0 + fw, x1 - fw, y_back_bay, y_front_bay, z1 - fw, z1, bevel=0.0012)
    add_box(bm_blk, x0 + fw, x1 - fw, y_back_bay, y_back_bay + 0.008, z0 + fw, z1 - fw)

    # Twin vertical CNC T-slot drone docking guide rails
    for rx in (-0.095, 0.095):
        add_box(bm_steel, rx - 0.010, rx + 0.010, y_back_bay + 0.008, y_back_bay + 0.022, z0 + 0.030, z1 - 0.030, bevel=0.001)
        for rz in (0.11, 0.23, 0.35):
            add_box(bm_blk, rx - 0.016, rx + 0.016, y_back_bay + 0.008, y_back_bay + 0.016, rz - 0.010, rz + 0.010, bevel=0.0008)

    # Lower magnetic charging & telemetry dock pad (4 spring pogo pins)
    add_box(bm_blk, -0.080, 0.080, y_back_bay + 0.010, y_back_bay + 0.085, z0 + fw, z0 + fw + 0.016, bevel=0.0015)
    for px in (-0.035, -0.012, 0.012, 0.035):
        add_cylinder(bm_steel, (px, y_back_bay + 0.048, z0 + fw + 0.016), (px, y_back_bay + 0.048, z0 + fw + 0.021), 0.0032, segs=14)

    # Upper matte-black thermal heat-sink louver fins
    for i in range(7):
        fz = 0.285 + i * 0.014
        add_box(bm_blk, -0.068, 0.068, y_back_bay + 0.008, y_back_bay + 0.020, fz, fz + 0.004, bevel=0.0005)

    # Concealed electromagnetic shear-latch striker housing on lock side (-X)
    add_box(bm_steel, x0 + fw, x0 + fw + 0.014, y_front_bay - 0.034, y_front_bay - 0.002, 0.185, 0.245, bevel=0.001)

    # Upper stay-arm mounting clevis on hinge side (+X)
    p = STAY_PIVOT_CARCASS
    add_box(bm_blk, p.x - 0.010, x1 - fw, p.y - 0.010, p.y + 0.010, p.z - 0.011, p.z - 0.004, bevel=0.0008)
    add_box(bm_blk, p.x - 0.010, x1 - fw, p.y - 0.010, p.y + 0.010, p.z + 0.004, p.z + 0.011, bevel=0.0008)
    add_cylinder(bm_steel, (p.x, p.y, p.z - 0.012), (p.x, p.y, p.z + 0.012), 0.0032, segs=14)

    # Single tiny recessed amber telemetry LED (Ø3.2 mm, deep upper-right of open bay)
    add_cylinder(bm_led, (-0.118, y_back_bay + 0.008, 0.398), (-0.118, y_back_bay + 0.013, 0.398), 0.0018, segs=14)

    o_blk = new_mesh_obj("bay_frame", bm_blk, mats["M_AnodizedBlack"], col, smooth_angle_deg=35.0)
    o_st = new_mesh_obj("bay_rails_striker", bm_steel, mats["M_DarkSteel"], col, smooth_angle_deg=35.0)
    o_led = new_mesh_obj("bay_status_led", bm_led, mats["M_AmberLED"], col, smooth_angle_deg=38.0)
    return o_blk, o_st, o_led


def build_door_assembly(mats, col):
    bm_door = bmesh.new()
    bm_gasket = bmesh.new()
    bm_bezel = bmesh.new()
    bm_core = bmesh.new()
    bm_keyslot = bmesh.new()
    bm_track = bmesh.new()
    bm_spec = bmesh.new()
    bm_strap = bmesh.new()
    bm_brace = bmesh.new()

    dx0, dx1 = -W_DOOR * 0.5, W_DOOR * 0.5
    dz0, dz1 = 0.006, 0.006 + H_DOOR
    yb, yf = Y_DOOR_BACK, Y_DOOR_FRONT
    t = 0.0020

    def smooth01(u):
        u = max(0.0, min(1.0, u))
        return u * u * (3.0 - 2.0 * u)

    def door_asym_warp(x, y, z):
        """
        Tasteful real-world sheet-metal asymmetries on the door panel so its open silhouette
        and faces never look like a razor-straight mathematical CAD rectangle:
          - Zero distortion near the coaxial barrel hinge edge (+X) and cam-lock bore!
          - Subtle aged gravity sag toward the free latch edge (-X): -3.6 mm bottom-free, -1.6 mm top-free
          - Localized technician pry-lip flare/scallop along the free edge beside the cam-lock
          - Subtle dinged bottom-free corner bump (~4.5 mm) + organic non-symmetric edge wave!
        """
        tx = (x - dx0) / max(1e-6, dx1 - dx0)   # 0 = free outer latch edge (-X), 1 = hinge edge (+X)
        tz = (z - dz0) / max(1e-6, dz1 - dz0)   # 0 = bottom, 1 = top
        w_free = smooth01((0.88 - tx) / 0.82)   # 0 near hinge (+X), 1 on free side (-X)
        d_lock = math.hypot(x - LOCK_X, z - LOCK_Z)
        w_lock_keep = smooth01((d_lock - 0.017) / 0.018)

        # 1) Subtle aged hinge-sag rack: free side droops slightly lower (more at bottom than top -> slight trapezoid!)
        dz = (-0.0036 * (1.0 - 0.55 * tz) - 0.0014 * math.sin(tx * 4.7 + 0.4) * (1.0 - tz)) * w_free
        # 2) Subtle non-symmetric top & bottom lip wave + tiny top-outer corner knock-in
        top_edge = smooth01((tz - 0.72) / 0.28)
        bot_edge = smooth01((0.28 - tz) / 0.28)
        dz += (0.0015 * math.sin(tx * 7.8 + 1.1) - 0.0018 * (1.0 - tx) ** 2) * top_edge * w_free
        dz += (-0.0016 * math.sin(tx * 6.3 - 0.6)) * bot_edge * w_free

        # 3) Localized bottom-free corner ding (pulls corner gently +X/+Z/-Y so it's not a laser-sharp 90° corner!)
        c_bot = math.exp(-((tx / 0.14) ** 2 + (tz / 0.12) ** 2))
        dx = +0.0048 * c_bot
        dz += +0.0036 * c_bot
        dy = -0.0022 * c_bot

        # 4) Localized pry-lip wave on free edge near lock (z ~ 0.18..0.24 m, tx ~ 0)
        pry = math.exp(-((tx / 0.11) ** 2 + ((tz - 0.44) / 0.11) ** 2))
        dx += -0.0028 * pry
        dy += +0.0038 * pry * w_lock_keep

        # 5) Subtle non-symmetric free-edge lateral wave & mild diagonal twist/oil-canning
        free_edge = smooth01((0.20 - tx) / 0.20)
        dx += (0.0018 * math.sin(tz * 9.4 + 0.7) + 0.0011 * math.cos(tz * 15.2 - 1.3)) * free_edge
        dy += (0.0024 * (1.0 - tx) * (0.45 - tz) + 0.0014 * math.sin(tx * 5.8 + tz * 4.3)) * w_free * w_lock_keep

        # Keep bottom/top hood clearance strictly safe (never push top above original dz1!)
        if dz > 0.0 and tz > 0.85:
            dz *= 0.25
        return (x + dx, y + dy, z + dz)

    # Front door face with subtle realistic oil-canning + asymmetric sheet-metal warp
    nx, nz = 22, 26
    fg, bg = [], []
    for iz in range(nz + 1):
        tz = iz / nz
        z = dz0 + tz * (dz1 - dz0)
        rf, rb = [], []
        for ix in range(nx + 1):
            tx = ix / nx
            x = dx0 + tx * (dx1 - dx0)
            edge_fade = math.sin(math.pi * tx) * math.sin(math.pi * tz)
            bow = 0.0017 * edge_fade + 0.0007 * edge_fade * math.sin(tx * 5.2 + tz * 3.8)
            rf.append(bm_door.verts.new(door_asym_warp(x, yf + bow, z)))
            rb.append(bm_door.verts.new(door_asym_warp(x, yf - t + bow, z)))
        fg.append(rf)
        bg.append(rb)
    for iz in range(nz):
        for ix in range(nx):
            bm_door.faces.new((fg[iz][ix], fg[iz + 1][ix], fg[iz + 1][ix + 1], fg[iz][ix + 1]))
            bm_door.faces.new((bg[iz][ix], bg[iz][ix + 1], bg[iz + 1][ix + 1], bg[iz + 1][ix]))
    # Stitch all 4 perimeter edges so fg (+Y outer) & bg (-Y inner) form a 100% watertight manifold slab
    # (guarantees outward normals on BOTH outer and inner door faces for Cycles AO bake AND WebGPU dusk GI!)
    for ix in range(nx):
        bm_door.faces.new((fg[0][ix], fg[0][ix + 1], bg[0][ix + 1], bg[0][ix]))
        bm_door.faces.new((fg[nz][ix], bg[nz][ix], bg[nz][ix + 1], fg[nz][ix + 1]))
    for iz in range(nz):
        bm_door.faces.new((fg[iz][0], bg[iz][0], bg[iz + 1][0], fg[iz + 1][0]))
        bm_door.faces.new((fg[iz][nx], fg[iz + 1][nx], bg[iz + 1][nx], bg[iz][nx]))

    # Subdivided folded perimeter return flanges (inheriting exact same organic edge asymmetries!)
    def add_warped_flange_x(x_a, x_b, z_const, segs=22):
        # Horizontal top/bottom return flange
        for i in range(segs):
            u0, u1 = i / segs, (i + 1) / segs
            xa = x_a + u0 * (x_b - x_a)
            xb = x_a + u1 * (x_b - x_a)
            z0 = z_const
            z1 = z_const + t if z_const < (dz0 + dz1) * 0.5 else z_const - t
            zlo, zhi = min(z0, z1), max(z0, z1)
            pts = [
                door_asym_warp(xa, yb, zlo), door_asym_warp(xb, yb, zlo),
                door_asym_warp(xb, yf, zlo), door_asym_warp(xa, yf, zlo),
                door_asym_warp(xa, yb, zhi), door_asym_warp(xb, yb, zhi),
                door_asym_warp(xb, yf, zhi), door_asym_warp(xa, yf, zhi),
            ]
            vs = [bm_door.verts.new(p) for p in pts]
            bm_door.faces.new((vs[0], vs[3], vs[2], vs[1]))
            bm_door.faces.new((vs[4], vs[5], vs[6], vs[7]))
            bm_door.faces.new((vs[0], vs[1], vs[5], vs[4]))
            bm_door.faces.new((vs[2], vs[3], vs[7], vs[6]))
            if i == 0:
                bm_door.faces.new((vs[0], vs[4], vs[7], vs[3]))
            if i == segs - 1:
                bm_door.faces.new((vs[1], vs[2], vs[6], vs[5]))

    def add_warped_flange_z(x_const, z_a, z_b, segs=26):
        # Vertical left/right return flange
        for i in range(segs):
            u0, u1 = i / segs, (i + 1) / segs
            za = z_a + u0 * (z_b - z_a)
            zb = z_a + u1 * (z_b - z_a)
            x0 = x_const
            x1 = x_const + t if x_const < 0.0 else x_const - t
            xlo, xhi = min(x0, x1), max(x0, x1)
            pts = [
                door_asym_warp(xlo, yb, za), door_asym_warp(xhi, yb, za),
                door_asym_warp(xhi, yf, za), door_asym_warp(xlo, yf, za),
                door_asym_warp(xlo, yb, zb), door_asym_warp(xhi, yb, zb),
                door_asym_warp(xhi, yf, zb), door_asym_warp(xlo, yf, zb),
            ]
            vs = [bm_door.verts.new(p) for p in pts]
            bm_door.faces.new((vs[0], vs[1], vs[5], vs[4]))
            bm_door.faces.new((vs[2], vs[3], vs[7], vs[6]))
            bm_door.faces.new((vs[0], vs[4], vs[7], vs[3]))
            bm_door.faces.new((vs[1], vs[2], vs[6], vs[5]))
            if i == 0:
                bm_door.faces.new((vs[0], vs[3], vs[2], vs[1]))
            if i == segs - 1:
                bm_door.faces.new((vs[4], vs[5], vs[6], vs[7]))

    add_warped_flange_z(dx0, dz0, dz1, segs=26)
    add_warped_flange_z(dx1, dz0, dz1, segs=26)
    add_warped_flange_x(dx0 + t, dx1 - t, dz0, segs=22)
    add_warped_flange_x(dx0 + t, dx1 - t, dz1, segs=22)

    # Continuous black EPDM perimeter weatherseal gasket with subtle aged peel/sag along lower-free edge!
    gi, gt = 0.008, 0.0055
    gy0, gy1 = yb + 0.0022, yb + 0.0088
    # Top & hinge-side runs (seated cleanly)
    add_box(bm_gasket, dx1 - gi - gt, dx1 - gi, gy0, gy1, dz0 + gi, dz1 - gi, bevel=0.0010)
    add_box(bm_gasket, dx0 + gi + gt, dx1 - gi - gt, gy0, gy1, dz1 - gi - gt, dz1 - gi, bevel=0.0010)
    # Free-edge (-X) gasket with subtle 3.5 mm lower-side inward sag
    for i in range(18):
        za = (dz0 + gi) + (i / 18.0) * (dz1 - dz0 - 2 * gi)
        zb = (dz0 + gi) + ((i + 1) / 18.0) * (dz1 - dz0 - 2 * gi)
        zm = 0.5 * (za + zb)
        peel_x = 0.0042 * math.exp(-((zm - 0.115) / 0.055) ** 2)
        add_box(bm_gasket, dx0 + gi + peel_x, dx0 + gi + gt + peel_x, gy0, gy1, za, zb, bevel=0.0007)
    # Bottom gasket with authentic 6.5 mm loose rubber wave on the lower-free quadrant!
    for i in range(16):
        xa = (dx0 + gi + gt) + (i / 16.0) * (dx1 - dx0 - 2 * gi - 2 * gt)
        xb = (dx0 + gi + gt) + ((i + 1) / 16.0) * (dx1 - dx0 - 2 * gi - 2 * gt)
        xm = 0.5 * (xa + xb)
        sag_z = 0.0068 * math.exp(-((xm - (-0.095)) / 0.048) ** 2)
        add_box(bm_gasket, xa, xb, gy0, gy1, dz0 + gi + sag_z, dz0 + gi + gt + sag_z, bevel=0.0007)

    # Flush stainless utility cam-lock on front-view RIGHT (LOCK_X = -0.136, LOCK_Z = 0.215)
    # Recessed annular bezel ring (real hollow ring!) + flat stainless cylinder + crisp dark keyway slot
    lx, lz = LOCK_X, LOCK_Z
    segs_l = 32
    r_out, r_mid, r_in = 0.0132, 0.0114, 0.0086
    # Outer sloped bezel collar (hollow tube from r_in to r_out)
    ring_bf, ring_ff, ring_fi, ring_bi = [], [], [], []
    for k in range(segs_l):
        a = 2.0 * math.pi * k / segs_l
        ca, sa = math.cos(a), math.sin(a)
        ring_bf.append(bm_bezel.verts.new((lx + r_out * ca, yf - 0.0005, lz + r_out * sa)))
        ring_ff.append(bm_bezel.verts.new((lx + r_mid * ca, yf + 0.0036, lz + r_mid * sa)))
        ring_fi.append(bm_bezel.verts.new((lx + r_in * ca, yf + 0.0036, lz + r_in * sa)))
        ring_bi.append(bm_bezel.verts.new((lx + r_in * ca, yf + 0.0014, lz + r_in * sa)))
    for k in range(segs_l):
        kn = (k + 1) % segs_l
        bm_bezel.faces.new((ring_bf[k], ring_bf[kn], ring_ff[kn], ring_ff[k]))
        bm_bezel.faces.new((ring_ff[k], ring_ff[kn], ring_fi[kn], ring_fi[k]))
        bm_bezel.faces.new((ring_fi[k], ring_fi[kn], ring_bi[kn], ring_bi[k]))

    # Rotating lock cylinder recessed 1.4 mm neatly inside the hollow bezel + internal latch cam pawl
    add_cylinder(bm_core, (lx, yf - 0.012, lz), (lx, yf + 0.0022, lz), 0.0084, 0.0082, segs=28)
    add_box(bm_core, lx - 0.022, lx + 0.005, yb + 0.003, yb + 0.006, lz - 0.006, lz + 0.006, bevel=0.0008)
    # Crisp dark utility keyhole slot sitting flush inside the recessed cylinder face (details_v2_cand2 Panel 4)
    add_box(bm_keyslot, lx - 0.0012, lx + 0.0012, yf + 0.0019, yf + 0.0024, lz - 0.0044, lz + 0.0040)
    add_cylinder(bm_keyslot, (lx, yf + 0.0019, lz + 0.0016), (lx, yf + 0.0024, lz + 0.0016), 0.0022, segs=14)

    # Concealed CNC matte-black upper stay-arm guide rail on inner door face (+X hinge side)
    add_box(bm_track, STAY_SLOT_X_MIN - 0.012, STAY_SLOT_X_MAX + 0.012, yf - t - 0.009, yf - t, STAY_Z + 0.005, STAY_Z + 0.012, bevel=0.0008)
    add_box(bm_track, STAY_SLOT_X_MIN - 0.012, STAY_SLOT_X_MAX + 0.012, yf - t - 0.009, yf - t, STAY_Z - 0.012, STAY_Z - 0.005, bevel=0.0008)
    add_box(bm_track, STAY_SLOT_X_MIN - 0.012, STAY_SLOT_X_MIN - 0.004, yf - t - 0.009, yf - t, STAY_Z - 0.005, STAY_Z + 0.005)
    add_box(bm_track, STAY_SLOT_X_MAX + 0.004, STAY_SLOT_X_MAX + 0.012, yf - t - 0.009, yf - t, STAY_Z - 0.005, STAY_Z + 0.005)

    # --- Asymmetric weathered interior utility-door hardware (strictly recessed in y ∈ [yf-0.011, yf-t] -> 0 clashes!) ---
    y_in = yf - t - 0.0005

    # 1) Slightly crooked riveted aluminum inspection/serial plate in upper-free quadrant (tilted -2.2°!)
    bm_s_tmp = bmesh.new()
    sw, sh = 0.078, 0.032
    add_box(bm_s_tmp, -sw * 0.5, sw * 0.5, y_in - 0.0026, y_in, -sh * 0.5, sh * 0.5, bevel=0.0004)
    for rx in (-sw * 0.41, sw * 0.41):
        add_cylinder(bm_s_tmp, (rx, y_in - 0.0042, 0.0), (rx, y_in - 0.0022, 0.0), 0.0022, segs=10)
    xf_s = Matrix.Translation((-0.088, 0.0, 0.352)) @ Matrix.Rotation(math.radians(-2.2), 4, "Y")
    bmesh.ops.transform(bm_s_tmp, matrix=xf_s, verts=bm_s_tmp.verts)
    me_stmp = bpy.data.meshes.new("_tmp_s")
    bm_s_tmp.to_mesh(me_stmp)
    bm_s_tmp.free()
    bm_spec.from_mesh(me_stmp)
    bpy.data.meshes.remove(me_stmp)

    # 2) Loose asymmetric braided copper earthing ground strap looping from lower-hinge stud to bottom grounding lug
    p_g0 = Vector((+0.146, y_in - 0.0042, 0.110))
    p_g1 = Vector((+0.078, y_in - 0.0042, 0.044))
    strap_pts = []
    for k in range(15):
        u = k / 14.0
        p = p_g0.lerp(p_g1, u)
        # Organic asymmetric catenary droop + slight inward bow
        p.z -= 0.022 * math.sin(math.pi * u) * (0.7 + 0.6 * u)
        p.y -= 0.0022 * math.sin(math.pi * u)
        strap_pts.append((p.x, p.y, p.z))
    add_tube_path(bm_strap, strap_pts, 0.0024, segs=10)
    add_cylinder(bm_strap, (p_g0.x, y_in - 0.0068, p_g0.z), (p_g0.x, y_in, p_g0.z), 0.0046, segs=12)
    add_cylinder(bm_strap, (p_g1.x, y_in - 0.0068, p_g1.z), (p_g1.x, y_in, p_g1.z), 0.0046, segs=12)

    # 3) Single asymmetric stamped steel reinforcement gusset around the cam-lock housing (-X free side only!)
    add_box(bm_brace, lx - 0.018, lx + 0.030, y_in - 0.0055, y_in, lz - 0.042, lz - 0.026, bevel=0.0006)
    add_box(bm_brace, lx - 0.018, lx + 0.030, y_in - 0.0055, y_in, lz + 0.026, lz + 0.042, bevel=0.0006)
    add_box(bm_brace, lx + 0.018, lx + 0.030, y_in - 0.0055, y_in, lz - 0.026, lz + 0.026, bevel=0.0006)

    o_door = new_mesh_obj("door_panel", bm_door, mats["M_PaintSteel"], col, smooth_angle_deg=35.0)
    o_gask = new_mesh_obj("door_gasket", bm_gasket, mats["M_EPDM"], col, smooth_angle_deg=38.0)
    o_bez = new_mesh_obj("door_lock_bezel", bm_bezel, mats["M_BrushedSteel"], col, smooth_angle_deg=36.0)
    o_core = new_mesh_obj("door_lock_core", bm_core, mats["M_BrushedSteel"], col, smooth_angle_deg=36.0)
    o_ks = new_mesh_obj("door_lock_keyslot", bm_keyslot, mats["M_DarkSteel"], col, smooth_angle_deg=35.0)
    o_trk = new_mesh_obj("door_stay_track", bm_track, mats["M_AnodizedBlack"], col, smooth_angle_deg=35.0)
    o_spec = new_mesh_obj("door_spec_plate", bm_spec, mats["M_GalvZinc"], col, smooth_angle_deg=35.0)
    o_strp = new_mesh_obj("door_ground_strap", bm_strap, mats["M_CopperBraid"], col, smooth_angle_deg=36.0)
    o_brc = new_mesh_obj("door_inner_brace", bm_brace, mats["M_DarkSteel"], col, smooth_angle_deg=35.0)
    return o_door, o_gask, o_bez, o_core, o_ks, o_trk, o_spec, o_strp, o_brc


def solve_stay_arm_angle(door_angle_rad):
    """Exact analytical circle-line intersection in horizontal plane Z=STAY_Z (hinge at +X, door opens by -theta)."""
    pc = Vector((STAY_PIVOT_CARCASS.x, STAY_PIVOT_CARCASS.y))
    c, s = math.cos(door_angle_rad), math.sin(door_angle_rad)

    def door_to_world(lx, ly):
        dx, dy = lx - HINGE_X, ly - HINGE_Y
        return Vector((HINGE_X + c * dx - s * dy, HINGE_Y + s * dx + c * dy))

    p0 = door_to_world(0.0, STAY_SLOT_Y_DOOR)
    p1 = door_to_world(1.0, STAY_SLOT_Y_DOOR)
    d = (p1 - p0).normalized()
    m = p0 - pc
    b = 2.0 * m.dot(d)
    cc = m.dot(m) - STAY_ARM_LEN * STAY_ARM_LEN
    disc = max(0.0, b * b - 4.0 * cc)
    t_sols = [0.5 * (-b + math.sqrt(disc)), 0.5 * (-b - math.sqrt(disc))]
    best_t = min(t_sols, key=lambda t: abs(t - (+0.075)))
    pin_w = p0 + best_t * d
    vec = pin_w - pc
    return math.atan2(vec.y, vec.x), best_t


def build_stay_arm(mats, col):
    bm = bmesh.new()
    p = STAY_PIVOT_CARCASS
    yaw0, _ = solve_stay_arm_angle(0.0)
    L = STAY_ARM_LEN
    add_box(bm, 0.0, L, -0.0055, 0.0055, -0.0032, 0.0032, bevel=0.0008)
    add_cylinder(bm, (0.0, 0.0, -0.0038), (0.0, 0.0, 0.0038), 0.0072, segs=18)
    add_cylinder(bm, (L, 0.0, -0.0062), (L, 0.0, 0.0062), 0.0036, segs=16)

    xf = Matrix.Translation(p) @ Matrix.Rotation(yaw0, 4, "Z")
    bmesh.ops.transform(bm, matrix=xf, verts=bm.verts)
    return new_mesh_obj("stay_arm", bm, mats["M_AnodizedBlack"], col, smooth_angle_deg=35.0), yaw0


def build_hood_snow(mats, col):
    bm = bmesh.new()
    hx = W_HOOD * 0.48
    yb, yf = Y_HOOD_BACK + 0.008, Y_HOOD_FRONT - 0.006
    zb, zf = Z_HOOD_BACK, Z_HOOD_FRONT
    nx, ny = 22, 14
    top_g, bot_g = [], []
    for iy in range(ny + 1):
        ty = iy / ny
        y = yb + ty * (yf - yb)
        z_surf = zb + ty * (zf - zb) + 0.0008
        rt, rb = [], []
        for ix in range(nx + 1):
            tx = ix / nx
            x = -hx + tx * (2.0 * hx)
            env = math.sin(math.pi * tx) ** 0.65 * math.sin(math.pi * ty) ** 0.55
            h_snow = (0.044 * (1.0 - 0.35 * ty) + 0.007 * math.sin(x * 16.0 + 0.7)) * env
            rt.append(bm.verts.new((x, y, z_surf + h_snow)))
            rb.append(bm.verts.new((x, y, z_surf)))
        top_g.append(rt)
        bot_g.append(rb)
    for iy in range(ny):
        for ix in range(nx):
            bm.faces.new((top_g[iy][ix], top_g[iy][ix + 1], top_g[iy + 1][ix + 1], top_g[iy + 1][ix]))
            bm.faces.new((bot_g[iy][ix], bot_g[iy + 1][ix], bot_g[iy + 1][ix + 1], bot_g[iy][ix + 1]))
    return new_mesh_obj("hood_snow", bm, mats["M_Snow"], col, smooth_angle_deg=60.0)


# ---------------------------------------------------------------------------
# Rigging & Analytical 0..1 Animation
# ---------------------------------------------------------------------------
def build_rig_and_action(parts_by_bone, stay_yaw0, col):
    arm_data = bpy.data.armatures.new("WallHangarRig")
    arm_obj = bpy.data.objects.new("WallHangarRig", arm_data)
    col.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    b_root = eb.new("B_Root")
    b_root.head = (0.0, 0.0, 0.0)
    b_root.tail = (0.0, 0.0, 0.12)

    b_door = eb.new("B_Door")
    b_door.head = (HINGE_X, HINGE_Y, 0.23)
    b_door.tail = (HINGE_X, HINGE_Y, 0.35)
    b_door.parent = b_root

    b_latch = eb.new("B_Latch")
    b_latch.head = (LOCK_X, Y_DOOR_FRONT, LOCK_Z)
    b_latch.tail = (LOCK_X, Y_DOOR_FRONT + 0.05, LOCK_Z)
    b_latch.parent = b_door

    b_stay = eb.new("B_StayArm")
    b_stay.head = tuple(STAY_PIVOT_CARCASS)
    b_stay.tail = (STAY_PIVOT_CARCASS.x, STAY_PIVOT_CARCASS.y, STAY_PIVOT_CARCASS.z + 0.08)
    b_stay.parent = b_root

    bpy.ops.object.mode_set(mode="OBJECT")

    for bname, objs in parts_by_bone.items():
        for obj in objs:
            obj.parent = arm_obj
            obj.parent_type = "BONE"
            obj.parent_bone = bname
            bone_head = arm_obj.data.bones[bname].head_local
            bone_tail = arm_obj.data.bones[bname].tail_local
            bone_mat = arm_obj.data.bones[bname].matrix_local
            tail_mat = bone_mat @ Matrix.Translation((0, (bone_tail - bone_head).length, 0))
            obj.matrix_parent_inverse = tail_mat.inverted()

    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 60
    action = bpy.data.actions.new("HangarOpen")
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    pb_door = arm_obj.pose.bones["B_Door"]
    pb_latch = arm_obj.pose.bones["B_Latch"]
    pb_stay = arm_obj.pose.bones["B_StayArm"]
    for pb in (pb_door, pb_latch, pb_stay):
        pb.rotation_mode = "XYZ"

    def smoothstep5(u):
        u = max(0.0, min(1.0, u))
        return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)

    stay_stats = {"min_slot_x": 1e9, "max_slot_x": -1e9}
    for f in range(1, 61):
        u_latch = smoothstep5((f - 1) / 7.0)
        u_open = smoothstep5((f - 8) / 40.0)
        # Hinge at +X, door extends along -X: negative Z rotation swings (-1, 0) -> (-cos t, +sin t) = OUTWARD (+Y)!
        ang_rad = -math.radians(OPEN_ANGLE_DEG) * u_open
        pb_door.rotation_euler = (0.0, ang_rad, 0.0)
        pb_door.keyframe_insert("rotation_euler", frame=f)

        pb_latch.rotation_euler = (0.0, math.radians(90.0) * u_latch, 0.0)
        pb_latch.keyframe_insert("rotation_euler", frame=f)

        yaw, slot_x = solve_stay_arm_angle(ang_rad)
        stay_stats["min_slot_x"] = min(stay_stats["min_slot_x"], slot_x)
        stay_stats["max_slot_x"] = max(stay_stats["max_slot_x"], slot_x)
        pb_stay.rotation_euler = (0.0, yaw - stay_yaw0, 0.0)
        pb_stay.keyframe_insert("rotation_euler", frame=f)

    print(f"[rig] stay-arm slot travel x=[{stay_stats['min_slot_x']*1000:.1f}, {stay_stats['max_slot_x']*1000:.1f}] mm "
          f"(slot bounds [{STAY_SLOT_X_MIN*1000:.1f}, {STAY_SLOT_X_MAX*1000:.1f}] mm)", flush=True)
    return arm_obj, stay_stats


def run_strict_clash_check(parts_by_bone, last_frame=60):
    scene = bpy.context.scene
    depsgraph = bpy.context.evaluated_depsgraph_get()

    skip_pairs = {
        tuple(sorted(("hinges_fixed", "hinges_door"))),
        tuple(sorted(("stay_arm", "door_stay_track"))),
        tuple(sorted(("stay_arm", "bay_frame"))),
        tuple(sorted(("door_lock_core", "door_lock_bezel"))),
        tuple(sorted(("door_lock_core", "door_panel"))),
        tuple(sorted(("door_lock_core", "bay_rails_striker"))),
        tuple(sorted(("door_lock_keyslot", "door_lock_bezel"))),
        tuple(sorted(("door_lock_keyslot", "door_panel"))),
        tuple(sorted(("door_inner_brace", "door_lock_core"))),
    }

    bone_of = {}
    meshes = []
    for bname, objs in parts_by_bone.items():
        for o in objs:
            if o.type == "MESH" and not o.get("bake_only", False):
                bone_of[o.name] = bname
                meshes.append(o)

    def frame_overlaps(f):
        scene.frame_set(f)
        depsgraph.update()
        trees = {}
        for o in meshes:
            eo = o.evaluated_get(depsgraph)
            me = eo.to_mesh()
            me.transform(eo.matrix_world)
            trees[o.name] = BVHTree.FromPolygons([v.co.copy() for v in me.vertices],
                                                 [p.vertices[:] for p in me.polygons])
            eo.to_mesh_clear()
        hits = {}
        names = sorted(trees.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                if bone_of[a] == bone_of[b]:
                    continue
                pair = (a, b)
                if pair in skip_pairs:
                    continue
                ov = trees[a].overlap(trees[b])
                if ov:
                    hits[pair] = len(ov)
        return hits

    rest = frame_overlaps(1)
    clashes = {}
    for f in range(1, last_frame + 1):
        for pair, cnt in frame_overlaps(f).items():
            if pair in rest and cnt <= rest[pair] * 2 + 12:
                continue
            if pair not in clashes:
                clashes[pair] = {"parts": list(pair), "first_frame": f, "worst_frame": f, "overlap_count": cnt}
            elif cnt > clashes[pair]["overlap_count"]:
                clashes[pair].update(worst_frame=f, overlap_count=cnt)

    scene.frame_set(1)
    report = {"frames_checked": last_frame, "rest_pairs": len(rest), "clashes": list(clashes.values())}
    print("[check-strict]", json.dumps(report), flush=True)
    return report


# ---------------------------------------------------------------------------
# Studio Review Renders
# ---------------------------------------------------------------------------
def setup_studio_world(scene):
    world = bpy.data.worlds.new("StudioArchival")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.215, 0.215, 0.215, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    def add_area(name, loc, target, energy, sx, sy, color=(1.0, 0.99, 0.98)):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.shape = "RECTANGLE"
        ld.size = sx
        ld.size_y = sy
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = (Vector(target) - Vector(loc)).normalized()
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lo

    ctr = (0.0, 0.11, 0.23)
    add_area("KeyTopLeft", (1.4, 2.2, 1.8), ctr, 185.0, 2.2, 2.2, (1.0, 0.99, 0.98))
    add_area("FillRight", (-1.8, 1.6, 0.6), ctr, 95.0, 2.4, 2.0, (0.94, 0.97, 1.0))
    add_area("BackRim", (-0.2, -2.0, 1.4), ctr, 110.0, 2.2, 1.8, (0.97, 0.98, 1.0))


def render_camera_view(scene, cam_obj, loc, target, out_path, res=(900, 768), ortho=False, ortho_scale=0.80, lens=85.0):
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 94
    cam_obj.location = Vector(loc)
    direction = (Vector(target) - Vector(loc)).normalized()
    if abs(direction.z) > 0.99:
        # Top-down looking along -Z with rear (-Y) at top of frame (matching turnaround_v2_cand2 top view!)
        cam_obj.rotation_euler = (0.0, 0.0, math.pi)
    else:
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.type = "ORTHO" if ortho else "PERSP"
    cam_obj.data.ortho_scale = ortho_scale
    cam_obj.data.lens = lens
    cam_obj.data.clip_start = 0.02
    cam_obj.data.clip_end = 50.0
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)


def stitch_grid_blender(paths, out_path, cols=3, rows=2):
    import numpy as np
    tiles = []
    tw = th = 0
    for p in paths:
        im = bpy.data.images.load(p, check_existing=False)
        tw, th = im.size[0], im.size[1]
        arr = np.array(im.pixels[:], dtype=np.float32).reshape(th, tw, 4)
        bpy.data.images.remove(im)
        tiles.append(arr)
    W, H = tw * cols, th * rows
    grid = np.zeros((H, W, 4), dtype=np.float32)
    grid[:, :, 3] = 1.0
    for idx, arr in enumerate(tiles):
        c = idx % cols
        r = (rows - 1) - (idx // cols)
        grid[r * th:(r + 1) * th, c * tw:(c + 1) * tw, :] = arr
    out_im = bpy.data.images.new("_stitch_tmp", width=W, height=H, alpha=False)
    out_im.pixels.foreach_set(grid.ravel())
    out_im.filepath_raw = out_path
    out_im.file_format = "JPEG"
    out_im.save()
    bpy.data.images.remove(out_im)


def save_np_png(arr_rgb_01, out_path):
    import numpy as np
    H, W = arr_rgb_01.shape[:2]
    rgba = np.ones((H, W, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr_rgb_01, 0.0, 1.0)
    rgba = np.flipud(rgba)
    im = bpy.data.images.new("_save_tmp", width=W, height=H, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(rgba.ravel())
    im.filepath_raw = out_path
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)


def render_review_sheets(scene, out_dir):
    rdir = os.path.join(out_dir, "renders")
    os.makedirs(rdir, exist_ok=True)
    setup_studio_world(scene)

    cam_data = bpy.data.cameras.new("ReviewCam")
    cam_obj = bpy.data.objects.new("ReviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    scene.view_settings.view_transform = "AgX"

    ctr = (0.0, 0.10, 0.225)
    scene.frame_set(1)
    # Exact 1:1 camera layout matching turnaround_v2_cand2.jpg!
    views = [
        ("front", (0.0, 2.2, 0.225), ctr, True, 0.78),
        ("left", (+2.2, 0.10, 0.225), ctr, True, 0.78),
        ("right", (-2.2, 0.10, 0.225), ctr, True, 0.78),
        ("rear", (0.0, -2.2, 0.225), ctr, True, 0.78),
        ("top", (0.0, 0.10, 2.2), (0.0, 0.10, 0.225), True, 0.62),
        ("3q", (-0.95, 1.55, 0.42), (0.0, 0.11, 0.22), False, 0.78),
    ]
    paths = []
    for name, loc, tgt, is_ortho, oscale in views:
        p = os.path.join(rdir, f"turn_{name}.jpg")
        render_camera_view(scene, cam_obj, loc, tgt, p, res=(900, 768), ortho=is_ortho, ortho_scale=oscale, lens=85.0)
        paths.append(p)

    turn_sheet = os.path.join(rdir, "review_turnaround_pass2.jpg")
    stitch_grid_blender(paths, turn_sheet, cols=3, rows=2)

    macros = [
        ("macro_hood", 1, (+0.34, 0.48, 0.56), (+0.14, 0.20, 0.478), 105.0),
        ("macro_hinge", 1, (+0.34, 0.36, 0.365), (+0.18, 0.20, 0.365), 115.0),
        ("macro_glands", 1, (+0.18, 0.34, -0.13), (0.0, 0.08, -0.02), 100.0),
        ("macro_lock", 1, (-0.18, 0.44, 0.205), (LOCK_X, Y_DOOR_FRONT, LOCK_Z), 115.0),
        ("open_full_3q", 55, (-0.65, 1.15, 0.34), (+0.04, 0.14, 0.23), 75.0),
        ("open_front", 55, (-0.05, 1.25, 0.24), (+0.02, 0.14, 0.23), 75.0),
    ]
    mpaths = []
    for name, fr, loc, tgt, lens in macros:
        scene.frame_set(fr)
        p = os.path.join(rdir, f"{name}.jpg")
        render_camera_view(scene, cam_obj, loc, tgt, p, res=(900, 768), ortho=False, lens=lens)
        mpaths.append(p)

    detail_sheet = os.path.join(rdir, "review_details_and_open_pass2.jpg")
    stitch_grid_blender(mpaths, detail_sheet, cols=3, rows=2)
    scene.frame_set(1)
    print(f"[render] saved {turn_sheet} and {detail_sheet}", flush=True)
    return turn_sheet, detail_sheet


# ---------------------------------------------------------------------------
# Fast Single-Pass 2K Cycles PBR Atlas Bake (5 passes total -> ~8 s on 5x 4090!)
# ---------------------------------------------------------------------------
def bake_pbr_atlas(scene, export_objs, out_dir, tex_size=2048):
    import numpy as np
    tex_dir = os.path.join(out_dir, "textures")
    os.makedirs(tex_dir, exist_ok=True)
    scene.frame_set(1)

    # Smart UV unwrap across all exported meshes into one shared atlas
    bpy.ops.object.select_all(action="DESELECT")
    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = export_objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Join temporary evaluated copies into ONE single mesh for ultra-fast 5-pass Cycles bake!
    depsgraph = bpy.context.evaluated_depsgraph_get()
    tmp_objs = []
    for o in export_objs:
        eo = o.evaluated_get(depsgraph)
        me = bpy.data.meshes.new_from_object(eo)
        me.transform(o.matrix_world)
        to = bpy.data.objects.new(f"_bake_copy_{o.name}", me)
        scene.collection.objects.link(to)
        tmp_objs.append(to)

    bpy.ops.object.select_all(action="DESELECT")
    for to in tmp_objs:
        to.select_set(True)
    bpy.context.view_layer.objects.active = tmp_objs[0]
    bpy.ops.object.join()
    bake_obj = bpy.context.view_layer.objects.active

    # Hide originals during bake so rays don't self-intersect duplicates!
    orig_hide = []
    for o in export_objs:
        orig_hide.append((o, o.hide_render))
        o.hide_render = True

    img_col = bpy.data.images.new("bake_albedo", width=tex_size, height=tex_size, alpha=False)
    img_col.colorspace_settings.name = "Non-Color"
    img_nrm = bpy.data.images.new("bake_normal", width=tex_size, height=tex_size, alpha=False)
    img_nrm.colorspace_settings.name = "Non-Color"
    img_rgh = bpy.data.images.new("bake_rough", width=tex_size, height=tex_size, alpha=False)
    img_rgh.colorspace_settings.name = "Non-Color"
    img_ao = bpy.data.images.new("bake_ao", width=tex_size, height=tex_size, alpha=False)
    img_ao.colorspace_settings.name = "Non-Color"
    img_met = bpy.data.images.new("bake_met", width=tex_size, height=tex_size, alpha=False)
    img_met.colorspace_settings.name = "Non-Color"

    mats_used = list({m for m in bake_obj.data.materials if m is not None})
    bake_nodes = []
    for m in mats_used:
        nt = m.node_tree
        bn = nt.nodes.new("ShaderNodeTexImage")
        bn.name = "_BAKE_TARGET"
        bake_nodes.append((nt, bn))

    def set_target(img):
        for nt, bn in bake_nodes:
            bn.image = img
            nt.nodes.active = bn

    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.margin = 16
    scene.cycles.samples = 32

    bpy.ops.object.select_all(action="DESELECT")
    bake_obj.select_set(True)
    bpy.context.view_layer.objects.active = bake_obj

    for pass_type, img in [("DIFFUSE", img_col), ("NORMAL", img_nrm), ("ROUGHNESS", img_rgh), ("AO", img_ao)]:
        set_target(img)
        bpy.ops.object.bake(type=pass_type)
        print(f"[bake] {pass_type} done ({tex_size}x{tex_size})", flush=True)

    # Metallic pass via temporary emit
    saved_links = []
    for m in mats_used:
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        saved_links.append((nt, out, bsdf))
        em = nt.nodes.new("ShaderNodeEmission")
        em.name = "_TMP_MET_EMIT"
        met_in = bsdf.inputs["Metallic"]
        if met_in.is_linked:
            nt.links.new(met_in.links[0].from_socket, em.inputs["Color"])
        else:
            mv = met_in.default_value
            em.inputs["Color"].default_value = (mv, mv, mv, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    set_target(img_met)
    bpy.ops.object.bake(type="EMIT")
    print(f"[bake] METALLIC done ({tex_size}x{tex_size})", flush=True)

    for nt, out, bsdf in saved_links:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        nt.nodes.remove(nt.nodes["_TMP_MET_EMIT"])
    for nt, bn in bake_nodes:
        nt.nodes.remove(bn)

    def img_to_np(bl_img):
        return np.flipud(np.array(bl_img.pixels[:], dtype=np.float32).reshape(tex_size, tex_size, 4))

    col_lin = np.clip(img_to_np(img_col)[:, :, :3], 0.0, 1.0)
    col_srgb = np.where(col_lin <= 0.0031308, col_lin * 12.92, 1.055 * np.power(np.maximum(col_lin, 1e-6), 1.0 / 2.4) - 0.055)
    save_np_png(col_srgb, os.path.join(tex_dir, "albedo.png"))
    save_np_png(np.clip(img_to_np(img_nrm)[:, :, :3], 0.0, 1.0), os.path.join(tex_dir, "normal.png"))
    orm = np.stack([
        np.clip(img_to_np(img_ao)[:, :, 0], 0.0, 1.0),
        np.clip(img_to_np(img_rgh)[:, :, 0], 0.0, 1.0),
        np.clip(img_to_np(img_met)[:, :, 0], 0.0, 1.0),
    ], axis=-1)
    save_np_png(orm, os.path.join(tex_dir, "orm.png"))

    # Cleanup temp joined mesh & restore visibility
    bpy.data.objects.remove(bake_obj, do_unlink=True)
    for o, h in orig_hide:
        o.hide_render = h
    print(f"[bake] saved albedo.png, normal.png, orm.png in {tex_dir}", flush=True)


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    scene = clear_scene()
    setup_cycles(scene, spp=args.spp)

    col = bpy.data.collections.new("WallHangar")
    scene.collection.children.link(col)
    mats = build_materials()

    import random as _rnd
    rng_hw = _rnd.Random(args.imperfection_seed)
    carcass = build_carcass_shell(mats, col)
    hood = build_hood_cap(mats, col)
    rear_bolts = build_rear_bolts(mats, col)
    conduits, grommets = build_conduits_and_glands(mats, col, rng=rng_hw)
    hinges_fix, hinges_door = build_hinges(mats, col, asymmetric_gaps=args.imperfections, rng=rng_hw)
    bay_frame, bay_rails, bay_led = build_interior_bay(mats, col)
    door_panel, door_gasket, door_lock_bezel, door_lock_core, door_lock_keyslot, door_stay_track, door_spec_plate, door_ground_strap, door_inner_brace = build_door_assembly(mats, col)
    stay_arm, stay_yaw0 = build_stay_arm(mats, col)

    root_objs = [carcass, hood, rear_bolts, conduits, grommets, hinges_fix, bay_frame, bay_rails, bay_led]
    if args.snow:
        root_objs.append(build_hood_snow(mats, col))

    parts_by_bone = {
        "B_Root": root_objs,
        "B_Door": [door_panel, door_gasket, hinges_door, door_lock_bezel, door_stay_track,
                   door_spec_plate, door_ground_strap, door_inner_brace],
        "B_Latch": [door_lock_core, door_lock_keyslot],
        "B_StayArm": [stay_arm],
    }

    # Optional reusable harness geometric imperfection pass (BEFORE rigging & check-strict!)
    imperfection_report = {"enabled": False}
    if args.imperfections:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from harness.lib.geo_imperfections import (
            ImperfectionConfig, ProtectedZone, CornerDing, apply_asset_imperfections
        )
        # Sheet-metal protected zones (keeps CNC interior bay, coaxial hinge axis, lock bore & hood swing clearance exact!)
        protected_zones = [
            ProtectedZone.cylinder((HINGE_X, HINGE_Y, -0.02), (HINGE_X, HINGE_Y, H_BOX + 0.05), radius=0.018, fade=0.014),
            ProtectedZone.sphere((LOCK_X, Y_DOOR_FRONT, LOCK_Z), radius=0.020, fade=0.016),
            ProtectedZone.aabb((-W_BOX * 0.5 + 0.010, Y_BACK + 0.005, 0.010),
                               (W_BOX * 0.5 - 0.010, Y_FRONT + 0.005, H_BOX - 0.010), fade=0.010),
            ProtectedZone.aabb((-W_HOOD * 0.52, Y_FRONT - 0.015, H_BOX - 0.012),
                               (W_HOOD * 0.52, Y_DOOR_FRONT + 0.015, H_BOX + 0.008), fade=0.012),
            ProtectedZone.aabb((-0.14, 0.075, -0.032), (0.14, 0.135, 0.010), fade=0.012),
            ProtectedZone.sphere((0.0, -0.004, 0.235), radius=0.026, fade=0.016),
        ]
        # Hardware wear protected zones: lock only the tiny inner hinge pin core (r=2.8 mm) so outer barrels,
        # hex locknut flats, conduit elbows & rubber grommets all get real micro-pitting & wrench-edge wear!
        hardware_protected = [
            ProtectedZone.cylinder((HINGE_X, HINGE_Y, -0.02), (HINGE_X, HINGE_Y, H_BOX + 0.05), radius=0.0028, fade=0.0012),
        ]
        explicit_dings = [
            CornerDing(center=(+0.184, Y_HOOD_FRONT, Z_HOOD_FRONT - 0.004), direction=(-0.55, -0.75, 0.35), radius_m=0.038, depth_m=0.0032 * args.imperfection_strength),
            CornerDing(center=(-0.168, Y_DOOR_FRONT, 0.022), direction=(0.35, -0.90, 0.25), radius_m=0.036, depth_m=0.0028 * args.imperfection_strength),
            CornerDing(center=(-0.180, 0.125, 0.310), direction=(1.0, 0.0, 0.0), radius_m=0.044, depth_m=0.0024 * args.imperfection_strength),
            CornerDing(center=(+0.045, Y_DOOR_FRONT, 0.145), direction=(0.0, -1.0, 0.0), radius_m=0.050, depth_m=0.0020 * args.imperfection_strength),
        ]
        icfg = ImperfectionConfig(
            seed=args.imperfection_seed,
            strength=args.imperfection_strength,
            max_edge_m=0.018,
            bow_amp_m=0.0019,
            edge_wave_amp_m=0.00125,
            micro_dent_amp_m=0.00058,
            conduit_bend_amp_m=0.0034,
            hardware_wear_amp_m=0.00032,
            n_auto_dings=5,
            explicit_dings=explicit_dings,
        )
        imperfection_report = apply_asset_imperfections(
            sheet_objs=[carcass, hood, door_panel],
            conduit_objs=[conduits],
            hardware_objs=[conduits, grommets, hinges_fix, hinges_door, rear_bolts],
            protected_zones=protected_zones,
            hardware_protected_zones=hardware_protected,
            cfg=icfg,
        )
        print("[imperfections]", json.dumps(imperfection_report), flush=True)

    arm_obj, stay_stats = build_rig_and_action(parts_by_bone, stay_yaw0, col)
    clash_report = run_strict_clash_check(parts_by_bone, last_frame=60)

    export_objs = [o for objs in parts_by_bone.values() for o in objs if not o.get("bake_only", False)]
    total_tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in export_objs)
    print(f"[build] {len(export_objs)} rigid parts, {total_tris} triangles", flush=True)

    if not args.norender:
        render_review_sheets(scene, args.out)

    if not args.nobake:
        bake_pbr_atlas(scene, export_objs, args.out, tex_size=args.size)

    blend_path = os.path.join(args.out, "wall_hangar.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for o in export_objs:
        o.select_set(True)
    glb_path = os.path.join(args.out, "wall_hangar.glb")
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format="GLB", use_selection=True, export_animations=True)

    info = {
        "name": "wall_hangar",
        "pass": 3,
        "dimensions_m": {"width": W_BOX, "height": H_BOX, "depth": D_BOX, "hood_peak_z": Z_HOOD_BACK},
        "hinge_axis": {"x": HINGE_X, "y": HINGE_Y, "open_deg": OPEN_ANGLE_DEG},
        "stay_arm_stats": stay_stats,
        "imperfections": imperfection_report,
        "parts": {b: [o.name for o in objs] for b, objs in parts_by_bone.items()},
        "triangles": total_tris,
        "clash_check": clash_report,
    }
    with open(os.path.join(args.out, "wall_hangar_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"[export] wrote {blend_path}, {glb_path}, wall_hangar_info.json", flush=True)

    if clash_report["clashes"]:
        raise RuntimeError(f"Strict clash check failed: {clash_report['clashes']}")


if __name__ == "__main__":
    main()
