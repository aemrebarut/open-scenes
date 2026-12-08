#!/usr/bin/env python3
"""
Film-Grade Northern Britain 3D Botany Experiment Studio v2 (Blender 5.2.4 LTS + Cycles OptiX).

ZERO 2D wavy shaders. ZERO Perlin smoke fakes. ZERO flat-card cutouts for hero geometry.
Calibrated directly against real UK/Scotland wild botanical photographs!

Supports all 12 workflow families (F01..F12) x 6 standardized benchmark subjects (S1..S6):
  S1_buckler_fern         (Dryopteris dilatata + scaly stipes + dead understory + mossy soil)
  S2_sitka_sapling        (Picea sitchensis — 14 dense whorls, 150k+ individual 3D keeled needles)
  S3_overhang_bough_sky   (Overhanging wet Sitka spruce bough + bare twigs silhouetted against misty glen)
  S4_moss_rock_duff       (Rhytidiadelphus loreus feathery plumes + Sphagnum capitula + mossy schist + duff)
  S5_bracken_tussock_mix  (Senescent russet Pteridium aquilinum + golden Molinia + Valley CC0 grasses + Heather)
  S6_full_foreground_bank (Full 7-layer Scottish woodland transect: peat/puddle/duff -> moss -> grasses ->
                           buckler/lady/bracken ferns -> heather -> Sitka sapling -> flared mossy Sitka buttress)
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler, noise


ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "scenes/03-forest-house/assets"
PH_MODELS = ASSETS / "cc0/polyhaven/models"
PH_TEX = ASSETS / "cc0/polyhaven/textures"
VALLEY_DIR = ASSETS / "cc0/valley"
MARSO_V1 = ASSETS / "materials"
MARSO_V2 = ASSETS / "materials_v2"
API_3D = ASSETS / "api_3d"


# ---------------------------------------------------------------------------
# Cycles OptiX setup (preserves loaded Blender 5.2 extensions like Modular Tree!)
# ---------------------------------------------------------------------------
def clear_scene():
    """Clean all scene data WITHOUT wiping loaded addons (preserves Modular Tree 5.6.0!)."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.curves):
        for item in list(col):
            if item.users == 0:
                col.remove(item)


def setup_cycles(samples: int = 96, res_x: int = 1024, res_y: int = 720, use_denoise: bool = True):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.cycles.use_denoising = use_denoise
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
        sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    sc.cycles.max_bounces = 8
    sc.cycles.diffuse_bounces = 4
    sc.cycles.glossy_bounces = 4
    sc.cycles.transmission_bounces = 8
    sc.cycles.transparent_max_bounces = 12
    sc.cycles.volume_bounces = 2
    sc.render.resolution_x = res_x
    sc.render.resolution_y = res_y
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"

    try:
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        sc.view_settings.view_transform = "Filmic"
    sc.view_settings.exposure = 0.15

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type in ("OPTIX", "CUDA")]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type in ("OPTIX", "CUDA"))
                print(f"[CYCLES] Backend={backend}, GPUs={len(gpus)} ({[d.name for d in gpus]})")
                break
        except Exception:
            continue


def load_img(path: Path, colorspace: str = "sRGB"):
    if not path or not path.exists():
        return None
    img = bpy.data.images.load(str(path), check_existing=True)
    try:
        img.colorspace_settings.name = colorspace
    except Exception:
        pass
    return img


def set_inp(bsdf, names, val):
    if isinstance(names, str):
        names = [names]
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = val
            return bsdf.inputs[n]
    return None


# ---------------------------------------------------------------------------
# Physically-Based Scottish Optical Botanical Shaders (Calibrated to Wild Photos)
# ---------------------------------------------------------------------------
def make_botanical_shader(
    name: str,
    base_rgb: tuple,
    subsurf_rgb: tuple = None,
    roughness: float = 0.42,
    wetness: float = 0.75,
    translucency: float = 0.16,
    sss_weight: float = 0.20,
    sheen: float = 0.0,
    glaucous: float = 0.0,
    variation: float = 0.22,
    bump_scale: float = 90.0,
    bump_strength: float = 0.20,
    dark_tip_rgb: tuple = None,
    use_vcol: bool = False,
    microflake_vol: bool = False,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    # Authentic wet darkening on porous tissue (stronger on dry bark/peat, subtler on waxy cuticle)
    wet_darken = 1.0 - 0.24 * max(0.0, min(1.0, wetness))
    r0, g0, b0 = base_rgb[0] * wet_darken, base_rgb[1] * wet_darken, base_rgb[2] * wet_darken

    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 12.0
    n1.inputs["Detail"].default_value = 9.0
    n1.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])

    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = bump_scale
    n2.inputs["Detail"].default_value = 6.0
    n2.inputs["Roughness"].default_value = 0.55
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    c_a = (r0, g0, b0, 1.0)
    c_b = (
        (dark_tip_rgb[0] * wet_darken, dark_tip_rgb[1] * wet_darken, dark_tip_rgb[2] * wet_darken, 1.0)
        if dark_tip_rgb else (r0 * 0.56, g0 * 0.72, b0 * 0.48, 1.0)
    )
    mix_col.inputs[6].default_value = c_a
    mix_col.inputs[7].default_value = c_b

    mul_f = nt.nodes.new("ShaderNodeMath")
    mul_f.operation = "MULTIPLY"
    mul_f.inputs[1].default_value = min(1.0, variation * 2.2)
    nt.links.new(n1.outputs["Fac"], mul_f.inputs[0])
    nt.links.new(mul_f.outputs["Value"], mix_col.inputs["Factor"])
    col_out = mix_col.outputs[2]

    if use_vcol:
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        v_mix = nt.nodes.new("ShaderNodeMix")
        v_mix.data_type = "RGBA"
        v_mix.blend_type = "MULTIPLY"
        v_mix.inputs["Factor"].default_value = 0.90
        nt.links.new(col_out, v_mix.inputs[6])
        nt.links.new(vcol.outputs["Color"], v_mix.inputs[7])
        col_out = v_mix.outputs[2]

    if glaucous > 0.01:
        fres = nt.nodes.new("ShaderNodeLayerWeight")
        fres.inputs["Blend"].default_value = 0.30
        g_mix = nt.nodes.new("ShaderNodeMix")
        g_mix.data_type = "RGBA"
        g_mul = nt.nodes.new("ShaderNodeMath")
        g_mul.operation = "MULTIPLY"
        g_mul.inputs[1].default_value = glaucous
        nt.links.new(fres.outputs["Facing"], g_mul.inputs[0])
        nt.links.new(g_mul.outputs["Value"], g_mix.inputs["Factor"])
        nt.links.new(col_out, g_mix.inputs[6])
        g_mix.inputs[7].default_value = (0.14 * wet_darken, 0.25 * wet_darken, 0.24 * wet_darken, 1.0)
        col_out = g_mix.outputs[2]

    nt.links.new(col_out, bsdf.inputs["Base Color"])

    r_map = nt.nodes.new("ShaderNodeMapRange")
    r_map.inputs["From Min"].default_value = 0.2
    r_map.inputs["From Max"].default_value = 0.8
    r_lo = max(0.08, roughness * (1.0 - 0.50 * wetness))
    r_hi = min(0.95, roughness * (1.0 - 0.14 * wetness) + 0.14)
    r_map.inputs["To Min"].default_value = r_lo
    r_map.inputs["To Max"].default_value = r_hi
    nt.links.new(n1.outputs["Fac"], r_map.inputs["Value"])
    nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Physical dielectric water clearcoat (n_water = 1.333 -> F0 = 0.02037)
    set_inp(bsdf, ["IOR"], 1.44)
    set_inp(bsdf, ["Specular IOR Level"], 0.44)
    set_inp(bsdf, ["Coat Weight", "Clearcoat"], wetness * 0.88)
    set_inp(bsdf, ["Coat Roughness", "Clearcoat Roughness"], max(0.035, 0.24 - 0.17 * wetness))
    set_inp(bsdf, ["Coat IOR"], 1.333)

    if sheen > 0.01:
        set_inp(bsdf, ["Sheen Weight", "Sheen"], sheen)
        set_inp(bsdf, ["Sheen Roughness"], 0.52)

    if sss_weight > 0.01:
        set_inp(bsdf, ["Subsurface Weight", "Subsurface"], sss_weight)
        set_inp(bsdf, ["Subsurface Scale"], 0.008)
        if "Subsurface Radius" in bsdf.inputs:
            bsdf.inputs["Subsurface Radius"].default_value = (0.38, 0.96, 0.18)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    bump.inputs["Distance"].default_value = 0.004
    nt.links.new(n2.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    if translucency > 0.01:
        trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tr_col = subsurf_rgb if subsurf_rgb else (min(1.0, base_rgb[0] * 1.5), min(1.0, base_rgb[1] * 2.2), base_rgb[2] * 0.65)
        trans.inputs["Color"].default_value = (tr_col[0], tr_col[1], tr_col[2], 1.0)
        nt.links.new(bump.outputs["Normal"], trans.inputs["Normal"])
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.inputs["Fac"].default_value = min(0.36, translucency)
        nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Family F10: SGGX Anisotropic Microflake Volume interior scattering!
    if microflake_vol:
        vol = nt.nodes.new("ShaderNodeVolumePrincipled")
        vol.inputs["Color"].default_value = (min(1.0, base_rgb[0] * 1.3), min(1.0, base_rgb[1] * 1.4), min(1.0, base_rgb[2] * 1.2), 1.0)
        vol.inputs["Density"].default_value = 18.0
        vol.inputs["Anisotropy"].default_value = 0.42
        nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    # Store true linear albedo on material custom prop for gsplat export!
    mat["botany_albedo"] = [float(r0), float(g0), float(b0)]
    return mat


def make_pbr_texture_shader(
    name: str,
    tex_dir: Path,
    uv_scale: float = 2.0,
    wetness: float = 0.72,
    disp_scale: float = 0.028,
    is_porous_peat: bool = False,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    def find_one(pats):
        if not tex_dir.exists():
            return None
        for pat in pats:
            hits = sorted(tex_dir.glob(pat))
            if hits:
                return hits[0]
        return None

    p_alb = find_one(["albedo.*", "Diffuse_*", "*diff*"])
    p_nrm = find_one(["normal.*", "nor_gl_*", "*nor*"])
    p_rgh = find_one(["roughness.*", "Rough_*", "*rough*"])
    p_dsp = find_one(["displacement.*", "Displacement_*", "*disp*"])

    if p_alb:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = load_img(p_alb, "sRGB")
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Value"].default_value = (0.36 if is_porous_peat else 0.58) * (1.15 - 0.35 * wetness)
        hsv.inputs["Saturation"].default_value = 1.0 + 0.16 * wetness
        nt.links.new(t.outputs["Color"], hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.018, 0.014, 0.010, 1.0)

    if p_rgh:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = load_img(p_rgh, "Non-Color")
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        rm = nt.nodes.new("ShaderNodeMapRange")
        if is_porous_peat:
            # Wet dark peat/humus is MATTE diffuse, never glossy concrete!
            rm.inputs["To Min"].default_value = 0.52
            rm.inputs["To Max"].default_value = 0.90
        else:
            rm.inputs["To Min"].default_value = max(0.14, 0.42 * (1.0 - wetness * 0.55))
            rm.inputs["To Max"].default_value = max(0.38, 0.88 * (1.0 - wetness * 0.30))
        nt.links.new(t.outputs["Color"], rm.inputs["Value"])
        nt.links.new(rm.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.72 if is_porous_peat else max(0.22, 0.65 - 0.32 * wetness)

    if p_nrm:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = load_img(p_nrm, "Non-Color")
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.35
        nt.links.new(t.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    # Porous forest floor gets minimal water film except inside real puddles; bark gets damp sheen!
    set_inp(bsdf, ["Coat Weight", "Clearcoat"], (wetness * 0.14) if is_porous_peat else (wetness * 0.55))
    set_inp(bsdf, ["Coat Roughness", "Clearcoat Roughness"], 0.34 if is_porous_peat else max(0.08, 0.28 - 0.16 * wetness))
    set_inp(bsdf, ["Coat IOR"], 1.333)

    if p_dsp and disp_scale > 0.0005:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = load_img(p_dsp, "Non-Color")
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        dp = nt.nodes.new("ShaderNodeDisplacement")
        dp.inputs["Scale"].default_value = disp_scale
        dp.inputs["Midlevel"].default_value = 0.5
        nt.links.new(t.outputs["Color"], dp.inputs["Height"])
        nt.links.new(dp.outputs["Displacement"], out.inputs["Displacement"])
        try:
            mat.cycles.displacement_method = "BOTH"
        except Exception:
            pass

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat["botany_albedo"] = [0.05, 0.04, 0.03]
    return mat


def make_herbarium_specimen_shader(name: str, spec_dir: Path, wetness: float = 0.80, translucency: float = 0.20):
    """Family F06: Delit 4K Marso macro-herbarium specimen PBR maps with alpha mask on curved 3D geometry!"""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    p_rgba = next(iter(sorted(spec_dir.glob("*_rgba.png"))), None)
    p_alb = spec_dir / "albedo.png"
    p_nrm = spec_dir / "normal.png"
    p_rgh = spec_dir / "roughness.png"

    tc = nt.nodes.new("ShaderNodeTexCoord")
    t_alb = nt.nodes.new("ShaderNodeTexImage")
    t_alb.image = load_img(p_alb if p_alb.exists() else p_rgba, "sRGB")
    nt.links.new(tc.outputs["UV"], t_alb.inputs["Vector"])
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Value"].default_value = 0.82
    nt.links.new(t_alb.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    if p_rgba and p_rgba.exists():
        t_a = nt.nodes.new("ShaderNodeTexImage")
        t_a.image = load_img(p_rgba, "sRGB")
        nt.links.new(tc.outputs["UV"], t_a.inputs["Vector"])
        nt.links.new(t_a.outputs["Alpha"], bsdf.inputs["Alpha"])

    if p_rgh.exists():
        t_r = nt.nodes.new("ShaderNodeTexImage")
        t_r.image = load_img(p_rgh, "Non-Color")
        nt.links.new(tc.outputs["UV"], t_r.inputs["Vector"])
        nt.links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])
    if p_nrm.exists():
        t_n = nt.nodes.new("ShaderNodeTexImage")
        t_n.image = load_img(p_nrm, "Non-Color")
        nt.links.new(tc.outputs["UV"], t_n.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 1.2
        nt.links.new(t_n.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    set_inp(bsdf, ["Coat Weight", "Clearcoat"], wetness * 0.88)
    set_inp(bsdf, ["Coat Roughness"], 0.06)
    set_inp(bsdf, ["Coat IOR"], 1.333)
    set_inp(bsdf, ["Subsurface Weight", "Subsurface"], translucency)
    set_inp(bsdf, ["Subsurface Scale"], 0.008)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat["botany_albedo"] = [0.055, 0.11, 0.035]
    return mat


def make_water_droplet_shader(name: str = "Mat_Raindrop"):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.98, 0.99, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.012
    set_inp(bsdf, ["IOR"], 1.333)
    set_inp(bsdf, ["Transmission Weight", "Transmission"], 0.98)
    set_inp(bsdf, ["Coat Weight", "Clearcoat"], 1.0)
    set_inp(bsdf, ["Coat Roughness"], 0.01)
    mat["botany_albedo"] = [0.85, 0.90, 0.95]
    return mat


def upgrade_imported_materials_wet(objs, wetness: float = 0.72, translucency: float = 0.12):
    seen = set()
    for obj in objs:
        if obj.type != "MESH" or not obj.data:
            continue
        for slot in obj.material_slots:
            mat = slot.material
            if not mat or mat.name in seen or not mat.use_nodes:
                continue
            seen.add(mat.name)
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if not bsdf:
                continue
            set_inp(bsdf, ["Coat Weight", "Clearcoat"], wetness * 0.82)
            set_inp(bsdf, ["Coat Roughness", "Clearcoat Roughness"], max(0.04, 0.22 - 0.15 * wetness))
            set_inp(bsdf, ["Coat IOR"], 1.333)
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = max(0.12, bsdf.inputs["Roughness"].default_value * (1.0 - 0.40 * wetness))
            if translucency > 0.01:
                set_inp(bsdf, ["Subsurface Weight", "Subsurface"], min(0.26, translucency * 1.35))
                set_inp(bsdf, ["Subsurface Scale"], 0.006)
            if "botany_albedo" not in mat:
                if bsdf.inputs["Base Color"].is_linked:
                    mat["botany_albedo"] = [0.065, 0.070, 0.055]
                else:
                    bc = bsdf.inputs["Base Color"].default_value
                    mat["botany_albedo"] = [float(bc[0]), float(bc[1]), float(bc[2])]


# ---------------------------------------------------------------------------
# BMesh Organic Primitives
# ---------------------------------------------------------------------------
def add_tube_along_points(bm, pts, radii, sides=5, vcol_layer=None, vcols=None, cap_end=True):
    n = len(pts)
    if n < 2:
        return
    rings = []
    prev_up = Vector((0, 0, 1))
    for i in range(n):
        tang = (pts[1] - pts[0]) if i == 0 else ((pts[-1] - pts[-2]) if i == n - 1 else (pts[i + 1] - pts[i - 1]))
        if tang.length < 1e-6:
            tang = Vector((0, 0, 1))
        else:
            tang.normalize()
        if abs(tang.dot(prev_up)) > 0.96:
            prev_up = Vector((1, 0, 0))
        side = tang.cross(prev_up).normalized()
        up = side.cross(tang).normalized()
        prev_up = up
        r = radii[i]
        rings.append([bm.verts.new(pts[i] + (side * math.cos(2 * math.pi * s / sides) + up * math.sin(2 * math.pi * s / sides)) * r) for s in range(sides)])

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        c0 = vcols[i] if vcols else None
        c1 = vcols[i + 1] if vcols else None
        for s in range(sides):
            sn = (s + 1) % sides
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.smooth = True
                if vcol_layer and c0 is not None:
                    for lp, col in zip(f.loops, (c0, c0, c1, c1)):
                        lp[vcol_layer] = col
            except ValueError:
                pass
    if cap_end and len(rings[-1]) >= 3:
        try:
            f = bm.faces.new(rings[-1]); f.smooth = True
            if vcol_layer and vcols:
                for lp in f.loops: lp[vcol_layer] = vcols[-1]
        except ValueError:
            pass


def add_3d_serrated_pinnule(bm, origin, fwd, right, up, length, width, lobes=6, cup=0.22, vcol_layer=None, col=(1, 1, 1, 1)):
    """
    v3 Ultra-Lacy Tripinnate Fern Pinnule (Dryopteris dilatata / Athyrium filix-femina):
    Deeply incised crenulate organic sub-lobes with fine tapered tips, subtle curved arch,
    and sunken midrib groove — survives 8x macro inspection right beside real wild photos!
    """
    n_seg = max(6, lobes * 2)
    left_v, mid_v, right_v = [], [], []
    for i in range(n_seg + 1):
        t = i / n_seg
        # Smooth organic lanceolate envelope tapering gracefully to a fine pointed bristle tip
        env = math.sin(math.pi * (t ** 0.68)) * (1.0 - 0.14 * t)
        # Deeply incised organic crenulate sub-lobes (each odd station projects outward as a scalloped lobe, even stations notch inward!)
        if 0 < i < n_seg:
            lobe_wave = 1.28 if (i % 2 == 1) else 0.54
            # Slight forward-swept organic asymmetry along lobe tips
            fwd_shift = (0.045 * length) if (i % 2 == 1) else 0.0
        else:
            lobe_wave = 1.0
            fwd_shift = 0.0
        w = max(0.0003, width * 0.54 * env * lobe_wave)
        # Natural gentle concave/convex lamina curl & tip droop
        droop = -length * 0.22 * (t ** 1.85)
        ripple = math.sin(t * math.pi * lobes) * width * 0.06
        c_pos = origin + fwd * (length * t) + up * droop
        if i == n_seg:
            tip = bm.verts.new(c_pos)
            left_v.append(tip); mid_v.append(tip); right_v.append(tip)
        else:
            mid_v.append(bm.verts.new(c_pos - up * (w * cup * 0.30)))
            left_v.append(bm.verts.new(c_pos + fwd * fwd_shift - right * w + up * (w * cup * 0.65 + ripple)))
            right_v.append(bm.verts.new(c_pos + fwd * fwd_shift + right * w + up * (w * cup * 0.65 - ripple)))

    for i in range(n_seg):
        if i == n_seg - 1:
            for tri in ((left_v[i], mid_v[i], mid_v[i + 1]), (mid_v[i], right_v[i], mid_v[i + 1])):
                try:
                    f = bm.faces.new(tri); f.smooth = True
                    if vcol_layer:
                        for lp in f.loops: lp[vcol_layer] = col
                except ValueError:
                    pass
        else:
            for quad in ((left_v[i], mid_v[i], mid_v[i + 1], left_v[i + 1]), (mid_v[i], right_v[i], right_v[i + 1], mid_v[i + 1])):
                try:
                    f = bm.faces.new(quad); f.smooth = True
                    if vcol_layer:
                        for lp in f.loops: lp[vcol_layer] = col
                except ValueError:
                    pass


# ---------------------------------------------------------------------------
# Species Builders v2 (Real-Photo Calibrated Density & Anatomy!)
# ---------------------------------------------------------------------------
def build_fern_crown(
    species: str = "broad_buckler",
    location: Vector = Vector((0, 0, 0)),
    scale: float = 1.0,
    seed: int = 1,
    mat_frond=None,
    mat_dead=None,
    mat_stipe=None,
    n_fronds: int = 13,
    n_dead: int = 5,
    wind_bend: float = 0.0,
    drop_points: list = None,
):
    rng = random.Random(seed)
    bm_live = bmesh.new()
    bm_stipe = bmesh.new()
    bm_dead = bmesh.new()
    vcol_live = bm_live.loops.layers.color.new("Col")
    vcol_dead = bm_dead.loops.layers.color.new("Col")

    def add_frond(bm_leaf, vcol_l, az, elev_deg, frond_len, is_dead=False, base_off=Vector((0, 0, 0))):
        arch = rng.uniform(0.55, 0.88) if not is_dead else rng.uniform(1.05, 1.38)
        twist_total = rng.uniform(-0.24, 0.24)
        dir_xy = Vector((math.cos(az), math.sin(az), 0.0))
        side_xy = Vector((-math.sin(az), math.cos(az), 0.0))
        elev = math.radians(elev_deg)
        # Optional Warp Cosserat wind deflection vector (+X wind gust!)
        wind_vec = Vector((wind_bend, 0.0, -abs(wind_bend) * 0.22))

        n_spine = 22
        pts, rads = [], []
        stipe_frac = 0.26 if species == "broad_buckler" else (0.18 if species == "lady_fern" else 0.42)
        for i in range(n_spine):
            t = i / (n_spine - 1)
            s_step = frond_len * t
            r_horiz = s_step * math.cos(elev - 0.48 * arch * (t ** 1.2))
            z_h = s_step * math.sin(elev) - 0.36 * frond_len * arch * (t ** 2.15)
            if is_dead:
                z_h = max(0.015, z_h * 0.42 + 0.04 * math.sin(t * math.pi))
            sway_lat = math.sin(t * math.pi * 1.4) * frond_len * rng.uniform(-0.04, 0.04)
            p = base_off + dir_xy * r_horiz + side_xy * sway_lat + Vector((0, 0, z_h)) + wind_vec * (frond_len * (t ** 2.2))
            pts.append(p)
            rads.append(max(0.0007, (0.0044 if species != "lady_fern" else 0.0028) * scale * (1.0 - 0.85 * t)))

        add_tube_along_points(bm_dead if is_dead else bm_stipe, pts, rads, sides=5)

        if species == "broad_buckler" and not is_dead:
            for _ in range(14):
                u = rng.uniform(0.02, 0.28)
                idx = min(n_spine - 2, int(u * (n_spine - 1)))
                p0 = pts[idx]
                ang = rng.uniform(0, 2 * math.pi)
                sv = Vector((math.cos(ang), math.sin(ang), rng.uniform(-0.4, 0.4))).normalized()
                add_3d_serrated_pinnule(
                    bm_stipe, p0, sv, Vector((0, 0, 1)).cross(sv).normalized(), Vector((0, 0, 1)),
                    length=0.013 * scale, width=0.0042 * scale, lobes=2, cup=0.06
                )

        n_pairs = 20 if species == "broad_buckler" else (24 if species == "lady_fern" else 15)
        for p_idx in range(n_pairs):
            u = stipe_frac + (0.98 - stipe_frac) * (p_idx / max(1, n_pairs - 1))
            f_idx = u * (n_spine - 1)
            i0 = min(n_spine - 2, int(f_idx))
            p_base = pts[i0].lerp(pts[i0 + 1], f_idx - i0)
            tang = (pts[i0 + 1] - pts[i0]).normalized()
            lat0 = Vector((0, 0, 1)).cross(tang)
            lat0 = lat0.normalized() if lat0.length > 1e-4 else side_xy
            up0 = tang.cross(lat0).normalized()
            tw = twist_total * u
            lat = (lat0 * math.cos(tw) + up0 * math.sin(tw)).normalized()
            up_v = (-lat0 * math.sin(tw) + up0 * math.cos(tw)).normalized()

            v_norm = (u - stipe_frac) / max(1e-4, 1.0 - stipe_frac)
            if species == "broad_buckler":
                pinna_len = frond_len * 0.29 * ((1.0 - v_norm) ** 0.70) * (0.86 + 0.28 * math.sin(v_norm * math.pi * 0.8))
            elif species == "lady_fern":
                pinna_len = frond_len * 0.23 * math.sin(math.pi * (v_norm ** 0.85))
            else:
                pinna_len = frond_len * 0.38 * ((1.0 - v_norm) ** 0.80)
            if pinna_len < 0.012 * scale:
                continue

            for side_s in (-1.0, 1.0):
                sweep = 0.24 + 0.36 * v_norm
                p_dir = (lat * side_s * math.cos(sweep) + tang * math.sin(sweep) + up_v * rng.uniform(0.04, 0.16)).normalized()
                p_up = up_v
                n_pc = 7
                p_pts, p_rads = [], []
                for k in range(n_pc):
                    kt = k / (n_pc - 1)
                    droop = -pinna_len * (0.20 if not is_dead else 0.45) * (kt * kt)
                    curl_lat = math.sin(kt * math.pi) * pinna_len * 0.06 * side_s
                    p_pts.append(p_base + p_dir * (pinna_len * kt) + p_up * droop + tang * curl_lat)
                    p_rads.append(max(0.00035, 0.0011 * scale * (1.0 - 0.75 * kt)))
                add_tube_along_points(bm_dead if is_dead else bm_stipe, p_pts, p_rads, sides=3)

                n_pinnules = max(4, int(12 * (pinna_len / (frond_len * 0.28 + 1e-4))))
                for j in range(n_pinnules):
                    jt = (j + 0.35) / n_pinnules
                    kf = jt * (n_pc - 1)
                    ki = min(n_pc - 2, int(kf))
                    org = p_pts[ki].lerp(p_pts[ki + 1], kf - ki)
                    ptang = (p_pts[ki + 1] - p_pts[ki]).normalized()
                    pl_side = p_up.cross(ptang).normalized()
                    for ps in (-1.0, 1.0):
                        enlarge = 1.50 if (species == "broad_buckler" and p_idx < 3 and j < 2 and ps * side_s < 0) else 1.0
                        l_len = pinna_len * 0.25 * (1.0 - 0.62 * jt) * enlarge * rng.uniform(0.88, 1.14)
                        l_wid = l_len * (0.46 if species == "broad_buckler" else (0.35 if species == "lady_fern" else 0.42))
                        if l_len < 0.004 * scale:
                            continue
                        fwd_l = (pl_side * ps * 0.82 + ptang * 0.52 + p_up * rng.uniform(-0.10, 0.14)).normalized()
                        right_l = ptang
                        up_l = fwd_l.cross(right_l).normalized()
                        if up_l.z < 0:
                            up_l = -up_l
                        if is_dead:
                            col = (rng.uniform(0.36, 0.58), rng.uniform(0.20, 0.34), rng.uniform(0.10, 0.18), 1.0)
                        elif species == "bracken_autumn":
                            sen = min(1.0, max(0.0, 0.38 + 0.62 * jt + 0.28 * v_norm + rng.uniform(-0.18, 0.18)))
                            col = (0.62 + 0.38 * sen, 0.62 - 0.34 * sen, 0.24 - 0.14 * sen, 1.0)
                        else:
                            yv = 0.82 + 0.28 * v_norm + rng.uniform(-0.10, 0.10)
                            col = (min(1.0, yv * 0.94), min(1.0, yv * 1.08), min(1.0, yv * 0.82), 1.0)
                        add_3d_serrated_pinnule(
                            bm_leaf, org, fwd_l, right_l, up_l, length=l_len, width=l_wid,
                            lobes=4 if l_len > 0.014 * scale else 3, cup=0.22 if not is_dead else 0.42,
                            vcol_layer=vcol_l, col=col,
                        )
                        if drop_points is not None and not is_dead and rng.random() < 0.025:
                            drop_points.append(location + org + fwd_l * l_len)

    golden = 2.39996323
    for i in range(n_fronds):
        az = i * golden + rng.uniform(-0.22, 0.22)
        if species == "bracken_autumn":
            bo = Vector((rng.uniform(-0.30, 0.30) * scale, rng.uniform(-0.30, 0.30) * scale, 0.0))
            elev = rng.uniform(52.0, 74.0)
            flen = rng.uniform(0.68, 1.08) * scale
        else:
            bo = Vector((rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025), 0.0))
            ring_t = i / max(1, n_fronds - 1)
            elev = 24.0 + 44.0 * (1.0 - ring_t) + rng.uniform(-6.0, 6.0)
            flen = rng.uniform(0.56, 0.90) * scale * (0.78 + 0.28 * ring_t)
        add_frond(bm_live, vcol_live, az, elev, flen, is_dead=False, base_off=bo)

    for _ in range(n_dead):
        az = rng.uniform(0, 2 * math.pi)
        bo = Vector((rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06), 0.0))
        add_frond(bm_dead, vcol_dead, az, rng.uniform(8.0, 22.0), rng.uniform(0.46, 0.76) * scale, is_dead=True, base_off=bo)

    created = []
    for suffix, bm, mat in (("Live", bm_live, mat_frond), ("Stipe", bm_stipe, mat_stipe), ("Dead", bm_dead, mat_dead)):
        if len(bm.verts) == 0:
            bm.free(); continue
        mesh = bpy.data.meshes.new(f"Fern_{species}_{suffix}_{seed}")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj.location = location
        if mat: obj.data.materials.append(mat)
        bpy.context.scene.collection.objects.link(obj)
        created.append(obj)
    return created


def build_herbarium_fern_crown(location: Vector, scale: float, seed: int, mat_herb, n_fronds: int = 14):
    """Family F06: Sculpted curved, cupped 3D frond meshes textured with Marso 4K delit herbarium maps!"""
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    golden = 2.39996323
    for i in range(n_fronds):
        az = i * golden + rng.uniform(-0.25, 0.25)
        ring_t = i / max(1, n_fronds - 1)
        elev = math.radians(24.0 + 42.0 * (1.0 - ring_t) + rng.uniform(-5, 5))
        flen = rng.uniform(0.55, 0.88) * scale
        fwid = flen * 0.42
        arch = rng.uniform(0.55, 0.90)
        d_xy = Vector((math.cos(az), math.sin(az), 0.0))
        s_xy = Vector((-math.sin(az), math.cos(az), 0.0))
        nx, ny = 8, 18
        grid = []
        for iy in range(ny + 1):
            v = iy / ny
            row = []
            rh = flen * v * math.cos(elev - 0.5 * arch * v)
            zh = max(0.01, flen * v * math.sin(elev) - 0.36 * flen * arch * (v ** 2.1))
            for ix in range(nx + 1):
                u = ix / nx
                s = (u - 0.5) * fwid * math.sin(math.pi * (v ** 0.7))
                # Natural 3D V-groove + longitudinal undulation
                z_cup = abs(u - 0.5) * 0.04 + 0.012 * math.sin(v * 14.0 + i)
                p = d_xy * rh + s_xy * s + Vector((0, 0, zh + z_cup))
                row.append(bm.verts.new(p))
            grid.append(row)
        for iy in range(ny):
            for ix in range(nx):
                f = bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
                f.smooth = True
                for lp, (uu, vv) in zip(f.loops, ((ix / nx, iy / ny), ((ix + 1) / nx, iy / ny), ((ix + 1) / nx, (iy + 1) / ny), (ix / nx, (iy + 1) / ny))):
                    lp[uv_l].uv = (uu, vv)
    mesh = bpy.data.meshes.new(f"HerbariumFern_{seed}")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    obj.location = location
    obj.data.materials.append(mat_herb)
    bpy.context.scene.collection.objects.link(obj)
    return [obj]


def populate_3d_sitka_needles(bm_needles, vcol_n, shoot_segments, target_needles: int, rng, drop_points=None, location=Vector((0, 0, 0))):
    """Populate woody Sitka shoots with lush, bushy 360° bottle-brush 3D 4-face keeled needles!"""
    total_len = sum((p1 - p0).length for p0, p1, _, _ in shoot_segments) + 1e-6
    needles_per_m = min(1450.0, max(520.0, target_needles / total_len))

    for p0, p1, rad, is_tip in shoot_segments:
        seg = p1 - p0
        slen = seg.length
        if slen < 0.005:
            continue
        tang = seg / slen
        up_ref = Vector((0, 0, 1)) if abs(tang.z) < 0.94 else Vector((1, 0, 0))
        side_a = tang.cross(up_ref).normalized()
        side_b = tang.cross(side_a).normalized()
        n_cnt = max(6, int(slen * needles_per_m))

        for k in range(n_cnt):
            t = (k + rng.uniform(0.05, 0.95)) / n_cnt
            phi = k * 2.399963 + rng.uniform(-0.22, 0.22)
            radial = side_a * math.cos(phi) + side_b * math.sin(phi)
            fwd_tilt = rng.uniform(0.38, 0.72) if not is_tip else rng.uniform(0.50, 0.85)
            ndir = (radial * math.sqrt(max(0.02, 1.0 - fwd_tilt * fwd_tilt)) + tang * fwd_tilt).normalized()
            n_pos = p0.lerp(p1, t) + radial * (rad * 0.75)
            # Authentic Sitka needle proportions: 18–27 mm long, 2.0–2.8 mm wide (lush full coverage!)
            n_len = rng.uniform(0.018, 0.027) * (0.88 if is_tip else 1.05)
            n_wid = rng.uniform(0.0020, 0.0028)

            br = rng.uniform(0.82, 1.24) * (1.18 if is_tip else 0.94)
            col_top = (min(1.0, 0.72 * br), min(1.0, 1.04 * br), min(1.0, 0.74 * br), 1.0)
            col_glauc = (min(1.0, 0.88 * br), min(1.0, 1.08 * br), min(1.0, 1.12 * br), 1.0)

            side = ndir.cross(Vector((0, 0, 1)))
            if side.length < 1e-4:
                side = ndir.cross(Vector((1, 0, 0)))
            side.normalize()
            upv = side.cross(ndir).normalized()

            v_base = bm_needles.verts.new(n_pos)
            mid = n_pos + ndir * (n_len * 0.50)
            v_top = bm_needles.verts.new(mid + upv * (n_wid * 0.40))
            v_bot = bm_needles.verts.new(mid - upv * (n_wid * 0.42))
            v_l = bm_needles.verts.new(mid - side * (n_wid * 0.55))
            v_r = bm_needles.verts.new(mid + side * (n_wid * 0.55))
            v_tip = bm_needles.verts.new(n_pos + ndir * n_len + upv * (n_len * 0.05))

            for verts, col in (
                ((v_base, v_r, v_top), col_top),
                ((v_base, v_top, v_l), col_top),
                ((v_r, v_tip, v_top), col_top),
                ((v_top, v_tip, v_l), col_top),
                ((v_base, v_bot, v_r), col_glauc),
                ((v_base, v_l, v_bot), col_glauc),
                ((v_bot, v_tip, v_r), col_glauc),
                ((v_l, v_tip, v_bot), col_glauc),
            ):
                try:
                    f = bm_needles.faces.new(verts)
                    f.smooth = False
                    for lp in f.loops:
                        lp[vcol_n] = col
                except ValueError:
                    pass
            if drop_points is not None and rng.random() < 0.002:
                drop_points.append(location + n_pos + ndir * n_len)


def build_sitka_spruce_sapling(
    location: Vector = Vector((0, 0, 0)),
    height: float = 1.65,
    seed: int = 7,
    mat_bark=None,
    mat_needle=None,
    mat_dead_twig=None,
    use_mtree: bool = False,
    needle_density: float = 1.0,
    wind_bend: float = 0.0,
    drop_points: list = None,
):
    """
    Lush, wild Scottish Sitka Spruce sapling (v2 — 14 tiered whorls + dense quaternary shoots +
    65,000–110,000 individual 3D keeled needles = 520k–880k real triangles — ZERO flat cards!).
    """
    rng = random.Random(seed)
    bm_wood = bmesh.new()
    bm_dead = bmesh.new()
    bm_needles = bmesh.new()
    vcol_n = bm_needles.loops.layers.color.new("Col")
    created = []
    shoot_segments = []

    mtree_ok = False
    if use_mtree:
        try:
            if not hasattr(bpy.ops, "mtree") or not hasattr(bpy.ops.mtree, "quick_generate"):
                bpy.ops.preferences.addon_enable(module="bl_ext.user_default.modular_tree")
            bpy.ops.mtree.quick_generate(seed=seed + 37, preset="PINE", add_leaves=False)
            mt_obj = bpy.context.active_object
            if mt_obj and mt_obj.type == "MESH" and len(mt_obj.data.vertices) > 500:
                bb = [Vector(c) for c in mt_obj.bound_box]
                zmin, zmax = min(v.z for v in bb), max(v.z for v in bb)
                sc_f = height / max(0.1, zmax - zmin)
                mt_obj.scale = (sc_f, sc_f, sc_f)
                bpy.context.view_layer.update()
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
                mt_obj.location = location + Vector((0, 0, -zmin * sc_f))
                if mat_bark:
                    mt_obj.data.materials.clear()
                    mt_obj.data.materials.append(mat_bark)
                created.append(mt_obj)

                # Extract real MTree branch skeleton + sprout lush fine Sitka twig sprays off outer MTree branches!
                mesh = mt_obj.data
                hd_attr = mesh.attributes.get("hierarchy_depth")
                rad_attr = mesh.attributes.get("radius")
                verts = mesh.vertices
                cand = []
                for e in mesh.edges:
                    v0, v1 = verts[e.vertices[0]], verts[e.vertices[1]]
                    if v0.co.z < height * 0.14:
                        continue
                    h_val = hd_attr.data[e.vertices[0]].value if hd_attr else 1.0
                    r_val = (rad_attr.data[e.vertices[0]].value * sc_f) if rad_attr else 0.008
                    if h_val >= 0.8 or r_val < 0.015:
                        p0, p1 = v0.co.copy(), v1.co.copy()
                        if (p1 - p0).length > 0.014:
                            cand.append((p0, p1, max(0.002, r_val), h_val >= 1.5))
                rng.shuffle(cand)
                for p0, p1, r_v, is_t in cand[:1400]:
                    shoot_segments.append((p0, p1, r_v, is_t))
                    # Sprout 2 paired lateral Sitka twiglets per outer MTree segment for lush real conifer density!
                    seg = (p1 - p0)
                    slen = seg.length
                    if slen > 0.025 and rng.random() < 0.55:
                        tang = seg / slen
                        lat = Vector((0, 0, 1)).cross(tang)
                        if lat.length > 1e-4:
                            lat.normalize()
                            for sgn in (-1.0, 1.0):
                                tw_d = (tang * 0.62 + lat * sgn * 0.72 + Vector((0, 0, rng.uniform(-0.1, 0.2)))).normalized()
                                tw_end = p0.lerp(p1, 0.5) + tw_d * rng.uniform(0.08, 0.17)
                                shoot_segments.append((p0.lerp(p1, 0.5), tw_end, 0.0018, True))
                mtree_ok = True
                print(f"[MTREE OK] Native Modular Tree 5.6.0 skeleton: {len(verts):,} verts, {len(shoot_segments):,} shoots")
        except Exception as e:
            print(f"[MTREE WARN] {e}")

    if not mtree_ok:
        n_tr = 20
        tr_pts, tr_rads = [], []
        lean_x, lean_y = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
        for i in range(n_tr):
            t = i / (n_tr - 1)
            z = height * t
            wob = 0.016 * math.sin(t * 7.5 + seed)
            wx = wind_bend * height * 0.25 * (t ** 2.2)
            tr_pts.append(Vector((lean_x * t + wob + wx, lean_y * t - wob * 0.6, z)))
            flare = 1.65 * math.exp(-t * 14.0)
            tr_rads.append(max(0.0028, height * 0.021 * ((1.0 - 0.88 * t) + flare * 0.45)))
        add_tube_along_points(bm_wood, tr_pts, tr_rads, sides=8)

        # 14 dense irregular Sitka whorls + inter-whorl shoots for authentic lush bushy Highland silhouette!
        n_whorls = 14
        for w in range(n_whorls):
            wt = 0.11 + 0.85 * (w / (n_whorls - 1))
            tr_i = min(n_tr - 2, int(wt * (n_tr - 1)))
            origin = tr_pts[tr_i].lerp(tr_pts[tr_i + 1], wt * (n_tr - 1) - tr_i)
            max_b_len = height * 0.44 * ((1.0 - wt * 0.84) ** 0.82)
            n_br = rng.randint(5, 8) if wt < 0.80 else rng.randint(4, 6)
            is_dead_tier = (w == 0 and rng.random() < 0.45)

            for b in range(n_br):
                az = (2.0 * math.pi * b / n_br) + w * 0.68 + rng.uniform(-0.24, 0.24)
                blen = max_b_len * rng.uniform(0.75, 1.28)
                pitch0 = math.radians(-14.0 + 46.0 * wt + rng.uniform(-8.0, 8.0))
                bdir = Vector((math.cos(az) * math.cos(pitch0), math.sin(az) * math.cos(pitch0), math.sin(pitch0))).normalized()
                bside = Vector((-math.sin(az), math.cos(az), 0.0))

                n_bseg = 8
                bpts, brads = [], []
                for k in range(n_bseg):
                    kt = k / (n_bseg - 1)
                    droop = -blen * 0.15 * math.sin(kt * math.pi) * (1.0 - 0.50 * wt) + blen * 0.09 * (kt ** 2.4)
                    wiggle = bside * (blen * 0.04 * math.sin(kt * 5.0 + b)) + Vector((wind_bend * blen * 0.35 * kt * kt, 0, 0))
                    bpts.append(origin + bdir * (blen * kt) + Vector((0, 0, droop)) + wiggle)
                    brads.append(max(0.0014, tr_rads[tr_i] * 0.34 * (1.0 - 0.76 * kt)))

                add_tube_along_points(bm_dead if is_dead_tier else bm_wood, bpts, brads, sides=5)
                if not is_dead_tier:
                    for k in range(1, n_bseg - 1):
                        shoot_segments.append((bpts[k], bpts[k + 1], brads[k], k >= n_bseg - 3))

                # Dense secondary + tertiary lateral bottle-brush twig fans!
                n_sec = max(3, int(9 * (1.0 - 0.50 * wt)))
                for si in range(n_sec):
                    st = 0.16 + 0.76 * (si / max(1, n_sec - 1))
                    sf = st * (n_bseg - 1)
                    s0 = min(n_bseg - 2, int(sf))
                    sorg = bpts[s0].lerp(bpts[s0 + 1], sf - s0)
                    stang = (bpts[s0 + 1] - bpts[s0]).normalized()
                    slat = Vector((0, 0, 1)).cross(stang)
                    slat = slat.normalized() if slat.length > 1e-4 else bside
                    for sgn in (-1.0, 1.0):
                        if rng.random() < 0.08:
                            continue
                        slen = blen * 0.48 * (1.0 - 0.50 * st) * rng.uniform(0.78, 1.24)
                        sdir = (stang * 0.62 + slat * sgn * 0.74 + Vector((0, 0, rng.uniform(-0.14, 0.26)))).normalized()
                        spts = [sorg, sorg + sdir * (slen * 0.52) + Vector((0, 0, -slen * 0.04)), sorg + sdir * slen + Vector((0, 0, slen * 0.05))]
                        srads = [brads[s0] * 0.52, brads[s0] * 0.34, 0.0011]
                        add_tube_along_points(bm_dead if is_dead_tier else bm_wood, spts, srads, sides=3)
                        if not is_dead_tier:
                            shoot_segments.append((spts[0], spts[1], srads[0], False))
                            shoot_segments.append((spts[1], spts[2], srads[1], True))
                            # Tertiary fine twiglets along both sides of secondary shoot!
                            if slen > 0.055:
                                for u_t in (0.35, 0.70):
                                    for tsgn in (-1.0, 1.0):
                                        torg = spts[0].lerp(spts[2], u_t)
                                        tdir = (sdir * 0.58 + slat * tsgn * 0.74 + Vector((0, 0, rng.uniform(-0.08, 0.22)))).normalized()
                                        tlen = slen * 0.52 * rng.uniform(0.75, 1.2)
                                        t_end = torg + tdir * tlen
                                        add_tube_along_points(bm_wood, [torg, t_end], [0.0012, 0.0007], sides=3)
                                        shoot_segments.append((torg, t_end, 0.0010, True))
        # Leader + top shoots
        for i in range(n_tr - 4, n_tr - 1):
            shoot_segments.append((tr_pts[i], tr_pts[i + 1], tr_rads[i], True))

    populate_3d_sitka_needles(bm_needles, vcol_n, shoot_segments, target_needles=int(82000 * needle_density), rng=rng, drop_points=drop_points, location=location)

    for suffix, bm, mat in (("Wood", bm_wood, mat_bark), ("DeadTwigs", bm_dead, mat_dead_twig), ("Needles3D", bm_needles, mat_needle)):
        if len(bm.verts) == 0:
            bm.free(); continue
        mesh = bpy.data.meshes.new(f"Sitka_{suffix}_{seed}")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj.location = location
        if mat: obj.data.materials.append(mat)
        bpy.context.scene.collection.objects.link(obj)
        created.append(obj)
    return created


def build_overhanging_sitka_bough(location: Vector, length: float = 2.1, seed: int = 19, mat_bark=None, mat_needle=None, mat_dead=None, density: float = 1.0, drop_points=None):
    """Subject S3: Sweeping rain-heavy overhanging mature Sitka spruce bough with drooping secondary curtains & 3D needles!"""
    rng = random.Random(seed)
    bm_w = bmesh.new(); bm_d = bmesh.new(); bm_n = bmesh.new()
    vcol_n = bm_n.loops.layers.color.new("Col")
    shoots = []

    # Main sweeping arched wooden bough entering from left (-X) toward right (+X)
    n_seg = 14
    bpts, brads = [], []
    for i in range(n_seg):
        t = i / (n_seg - 1)
        x = -length * 0.55 + length * t
        y = 0.08 * math.sin(t * 4.0)
        z = 0.25 * (1.0 - t) - 0.18 * math.sin(t * math.pi) + 0.10 * (t ** 2.6)
        bpts.append(Vector((x, y, z)))
        brads.append(max(0.004, 0.032 * (1.0 - 0.82 * t)))
    add_tube_along_points(bm_w, bpts, brads, sides=7)

    # Lush drooping lateral & curtain shoots!
    for i in range(2, n_seg - 1):
        t = i / (n_seg - 1)
        p0 = bpts[i]
        tang = (bpts[i + 1] - bpts[i]).normalized()
        for sgn in (-1.0, 1.0):
            for sub in range(2):
                slen = (0.52 - 0.22 * t) * rng.uniform(0.75, 1.25)
                sdir = (tang * 0.55 + Vector((0, sgn * 0.72, rng.uniform(-0.35, 0.12)))).normalized()
                sp = [p0, p0 + sdir * (slen * 0.5) + Vector((0, 0, -0.07)), p0 + sdir * slen + Vector((0, 0, -0.14))]
                sr = [brads[i] * 0.45, brads[i] * 0.28, 0.0014]
                add_tube_along_points(bm_w, sp, sr, sides=4)
                shoots.append((sp[0], sp[1], sr[0], False))
                shoots.append((sp[1], sp[2], sr[1], True))
                # Fine drooping needle curtains hanging from secondary bough!
                for u_c in (0.3, 0.65, 0.9):
                    corg = sp[0].lerp(sp[2], u_c)
                    for csgn in (-1.0, 1.0):
                        cdir = (sdir * 0.45 + Vector((0.2, csgn * 0.55, rng.uniform(-0.65, -0.15)))).normalized()
                        clen = rng.uniform(0.12, 0.26)
                        cend = corg + cdir * clen
                        add_tube_along_points(bm_w, [corg, cend], [0.0016, 0.0009], sides=3)
                        shoots.append((corg, cend, 0.0012, True))
    # Sparse bare dead underside twigs (classic Sitka spruce self-pruning realism cue!)
    for _ in range(10):
        idx = rng.randint(1, 6)
        p0 = bpts[idx]
        d = Vector((rng.uniform(-0.2, 0.5), rng.uniform(-0.8, 0.8), rng.uniform(-0.8, -0.2))).normalized()
        add_tube_along_points(bm_d, [p0, p0 + d * rng.uniform(0.14, 0.30)], [0.003, 0.001], sides=3)

    populate_3d_sitka_needles(bm_n, vcol_n, shoots, target_needles=int(72000 * density), rng=rng, drop_points=drop_points, location=location)
    created = []
    for suf, bm, mat in (("Wood", bm_w, mat_bark), ("Dead", bm_d, mat_dead), ("Needles3D", bm_n, mat_needle)):
        if len(bm.verts) == 0: bm.free(); continue
        m = bpy.data.meshes.new(f"OverhangBough_{suf}_{seed}")
        bm.to_mesh(m); bm.free()
        o = bpy.data.objects.new(m.name, m)
        o.location = location
        if mat: o.data.materials.append(mat)
        bpy.context.scene.collection.objects.link(o)
        created.append(o)
    return created


def build_moss_cushion_3d(
    location: Vector = Vector((0, 0, 0)),
    radius: float = 0.28,
    height: float = 0.11,
    species: str = "feather",
    seed: int = 11,
    mat_base=None,
    mat_shoots=None,
    shoot_count: int = 3200,
):
    """
    v2 Real-Photo-Calibrated Scottish Woodland Moss Cushion:
      - Lumpy organic textured cushion substrate (NO grey plastic!)
      - Blanketed in thousands of TRUE MULTI-LEAF BRANCHED FEATHERY PLUMES (Rhytidiadelphus loreus)
        or multi-rayed starry wet Sphagnum capitula!
    """
    rng = random.Random(seed)
    bm_c = bmesh.new()
    bmesh.ops.create_icosphere(bm_c, subdivisions=4, radius=1.0)
    uv_l = bm_c.loops.layers.uv.new("UVMap")
    for v in bm_c.verts:
        p = v.co
        if p.z < -0.02:
            p.z = -0.02
        else:
            n1 = noise.noise(p * 2.4 + Vector((seed * 1.7, seed * 0.9, 0.0)))
            n2 = noise.noise(p * 7.2 + Vector((0.0, seed * 2.3, 1.1)))
            p.x *= radius * (1.0 + 0.22 * n1)
            p.y *= radius * (1.0 - 0.18 * n1)
            p.z *= height * max(0.25, 1.0 + 0.36 * n1 + 0.16 * n2)
    bm_c.normal_update()
    for f in bm_c.faces:
        f.smooth = True
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.x * 3.5 + 0.5, lp.vert.co.y * 3.5 + 0.5)
    mesh_c = bpy.data.meshes.new(f"MossCushion_{species}_{seed}")
    bm_c.to_mesh(mesh_c); bm_c.free()
    obj_c = bpy.data.objects.new(mesh_c.name, mesh_c)
    obj_c.location = location
    if mat_base: obj_c.data.materials.append(mat_base)
    bpy.context.scene.collection.objects.link(obj_c)

    # Dense interlocking 3D multi-leaf feathery plumes / Sphagnum star capitula!
    bm_s = bmesh.new()
    vcol_s = bm_s.loops.layers.color.new("Col")
    for i in range(shoot_count):
        r_d = radius * (rng.random() ** 0.52) * 0.98
        ang = rng.uniform(0, 2 * math.pi)
        px, py = r_d * math.cos(ang), r_d * math.sin(ang)
        rn = r_d / max(1e-4, radius)
        z_dome = height * math.sqrt(max(0.01, 1.0 - rn * rn))
        n1 = noise.noise(Vector((px / radius * 2.4 + seed * 1.7, py / radius * 2.4 + seed * 0.9, z_dome / max(0.01, height))))
        pz = max(0.006, z_dome * (1.0 + 0.34 * n1) - 0.004)
        base = Vector((px, py, pz))
        up_n = Vector((px * 0.72 / radius, py * 0.72 / radius, 1.0)).normalized()

        if species == "sphagnum":
            # Dense starry 6-rayed golden-lime Sphagnum palustre capitulum + lower stem fascicles!
            s_h = rng.uniform(0.014, 0.028)
            head = base + up_n * s_h
            br = rng.uniform(0.78, 1.24)
            col_tip = (min(1.0, 0.96 * br), min(1.0, 1.06 * br), min(1.0, 0.52 * br), 1.0)
            for tier_z, n_rays, r_sc in ((0.0, 6, 1.0), (-0.008, 4, 0.75)):
                h_pt = head + up_n * tier_z
                for ray in range(n_rays):
                    ra = ray * (2.0 * math.pi / n_rays) + rng.uniform(-0.28, 0.28)
                    rdir = Vector((math.cos(ra), math.sin(ra), rng.uniform(-0.25, 0.35))).normalized()
                    side = rdir.cross(Vector((0, 0, 1)))
                    side = side.normalized() if side.length > 1e-4 else Vector((1, 0, 0))
                    rl = rng.uniform(0.008, 0.015) * r_sc
                    rw = rl * 0.36
                    v0 = bm_s.verts.new(h_pt)
                    v1 = bm_s.verts.new(h_pt + rdir * (rl * 0.52) + side * rw)
                    v2 = bm_s.verts.new(h_pt + rdir * rl - Vector((0, 0, rl * 0.25)))
                    v3 = bm_s.verts.new(h_pt + rdir * (rl * 0.52) - side * rw)
                    try:
                        f = bm_s.faces.new((v0, v1, v2, v3)); f.smooth = True
                        for lp in f.loops: lp[vcol_s] = col_tip
                    except ValueError:
                        pass
        else:
            # TRUE MULTI-LEAF FEATHERY MOSS PLUME (Rhytidiadelphus loreus — matches real wild macro photo!):
            # Curved arching stem with 7 pairs of tiny pointed reflexed micro-leaves!
            p_len = rng.uniform(0.028, 0.056)
            saz = rng.uniform(0, 2 * math.pi)
            pdir = (up_n * rng.uniform(0.42, 0.88) + Vector((math.cos(saz), math.sin(saz), 0.0)) * rng.uniform(0.45, 0.95)).normalized()
            side = pdir.cross(Vector((0, 0, 1)))
            side = side.normalized() if side.length > 1e-4 else Vector((1, 0, 0))
            up_p = side.cross(pdir).normalized()
            n_pairs = 6
            for k in range(n_pairs):
                kt = (k + 0.3) / n_pairs
                stem_p = base + pdir * (p_len * kt) + up_p * (p_len * 0.16 * math.sin(kt * math.pi)) - Vector((0, 0, p_len * 0.18 * kt * kt))
                br = (0.70 + 0.45 * kt) * rng.uniform(0.84, 1.18)
                col = (min(1.0, 0.88 * br), min(1.0, 1.12 * br), min(1.0, 0.42 * br), 1.0)
                ll = rng.uniform(0.006, 0.011) * (1.0 - 0.35 * kt)
                lw = ll * 0.34
                for sgn in (-1.0, 1.0):
                    ldir = (side * sgn * 0.78 + pdir * 0.42 + up_p * rng.uniform(0.05, 0.40)).normalized()
                    lside = ldir.cross(pdir).normalized()
                    v0 = bm_s.verts.new(stem_p)
                    v1 = bm_s.verts.new(stem_p + ldir * (ll * 0.5) + lside * lw)
                    v2 = bm_s.verts.new(stem_p + ldir * ll - up_p * (ll * 0.25))  # reflexed curved tip!
                    v3 = bm_s.verts.new(stem_p + ldir * (ll * 0.5) - lside * lw)
                    try:
                        f = bm_s.faces.new((v0, v1, v2, v3)); f.smooth = True
                        for lp in f.loops: lp[vcol_s] = col
                    except ValueError:
                        pass

    mesh_s = bpy.data.meshes.new(f"MossShoots_{species}_{seed}")
    bm_s.to_mesh(mesh_s); bm_s.free()
    obj_s = bpy.data.objects.new(mesh_s.name, mesh_s)
    obj_s.location = location
    if mat_shoots: obj_s.data.materials.append(mat_shoots)
    bpy.context.scene.collection.objects.link(obj_s)
    return [obj_c, obj_s]


def build_molinia_grass_tussock(location: Vector, scale: float, seed: int, mat_blade, n_blades: int = 240, autumn_straw: float = 0.62, wind_bend: float = 0.0):
    rng = random.Random(seed)
    bm = bmesh.new()
    vcol = bm.loops.layers.color.new("Col")
    for _ in range(n_blades):
        r0 = rng.uniform(0.0, 0.12) * scale
        az = rng.uniform(0, 2 * math.pi)
        base = Vector((r0 * math.cos(az), r0 * math.sin(az), 0.0))
        b_len = rng.uniform(0.28, 0.65) * scale
        b_wid = rng.uniform(0.004, 0.0085) * scale
        elev = math.radians(rng.uniform(35.0, 82.0))
        arch = rng.uniform(0.75, 1.65)
        dir_xy = Vector((math.cos(az), math.sin(az), 0.0))
        side_xy = Vector((-math.sin(az), math.cos(az), 0.0))
        is_straw = rng.random() < autumn_straw

        n_seg = 7
        lv, mv, rv = [], [], []
        for s in range(n_seg + 1):
            t = s / n_seg
            rh = b_len * t * math.cos(elev - 0.52 * arch * t)
            zh = max(0.005, b_len * t * math.sin(elev) - 0.42 * b_len * arch * (t ** 2.2))
            p = base + dir_xy * rh + Vector((wind_bend * b_len * 0.45 * t * t, 0.0, zh))
            w = b_wid * (1.0 - 0.88 * (t ** 1.4))
            if s == n_seg:
                vt = bm.verts.new(p); lv.append(vt); mv.append(vt); rv.append(vt)
            else:
                mv.append(bm.verts.new(p - Vector((0, 0, w * 0.25))))
                lv.append(bm.verts.new(p - side_xy * w + Vector((0, 0, w * 0.2))))
                rv.append(bm.verts.new(p + side_xy * w + Vector((0, 0, w * 0.2))))
        for s in range(n_seg):
            t = s / n_seg
            col = (0.98, 0.80 - 0.16 * t, 0.42 - 0.12 * t, 1.0) if is_straw else (0.50 + 0.35 * t, 0.82 - 0.10 * t, 0.28, 1.0)
            if s == n_seg - 1:
                for tri in ((lv[s], mv[s], mv[s + 1]), (mv[s], rv[s], mv[s + 1])):
                    try:
                        f = bm.faces.new(tri); f.smooth = True
                        for lp in f.loops: lp[vcol] = col
                    except ValueError: pass
            else:
                for q in ((lv[s], mv[s], mv[s + 1], lv[s + 1]), (mv[s], rv[s], rv[s + 1], mv[s + 1])):
                    try:
                        f = bm.faces.new(q); f.smooth = True
                        for lp in f.loops: lp[vcol] = col
                    except ValueError: pass
    mesh = bpy.data.meshes.new(f"Molinia_{seed}")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    obj.location = location
    if mat_blade: obj.data.materials.append(mat_blade)
    bpy.context.scene.collection.objects.link(obj)
    return [obj]


def build_heather_shrub(location: Vector, scale: float, seed: int, mat_wood, mat_foliage, mat_floret):
    rng = random.Random(seed)
    bm_w = bmesh.new(); bm_f = bmesh.new(); bm_fl = bmesh.new()
    n_stems = 18
    for i in range(n_stems):
        az = (2.0 * math.pi * i / n_stems) + rng.uniform(-0.3, 0.3)
        slen = rng.uniform(0.24, 0.50) * scale
        dir_xy = Vector((math.cos(az), math.sin(az), 0.0))
        pts, rads = [], []
        p = Vector((rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), 0.0))
        for k in range(7):
            t = k / 6.0
            pts.append(p.copy())
            rads.append(max(0.0012, 0.0045 * scale * (1.0 - 0.72 * t)))
            p += (dir_xy * rng.uniform(0.3, 0.7) + Vector((0, 0, rng.uniform(0.45, 0.85)))).normalized() * (slen / 6.0)
        add_tube_along_points(bm_w, pts, rads, sides=4)
        for k in range(2, 7):
            for _ in range(rng.randint(3, 5)):
                sdir = Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.3, 1.3))).normalized()
                sh_len = rng.uniform(0.07, 0.15) * scale
                p_end = pts[k] + sdir * sh_len
                add_tube_along_points(bm_w, [pts[k], p_end], [0.0012, 0.0006], sides=3)
                for m in range(12):
                    mt = (m + 0.5) / 12.0
                    mp = pts[k].lerp(p_end, mt)
                    for r_i in range(3):
                        ra = m * 1.9 + r_i * 2.094
                        ldir = Vector((math.cos(ra), math.sin(ra), 0.5)).normalized()
                        side = ldir.cross(Vector((0, 0, 1))).normalized()
                        ll = 0.009 * scale
                        try:
                            bm_f.faces.new((bm_f.verts.new(mp), bm_f.verts.new(mp + ldir * ll + side * 0.0024), bm_f.verts.new(mp + ldir * ll - side * 0.0024)))
                        except ValueError: pass
                    if mt > 0.42 and rng.random() < 0.36:
                        bmesh.ops.create_icosphere(bm_fl, subdivisions=1, radius=0.0034 * scale, matrix=Matrix.Translation(mp + Vector((rng.uniform(-0.004, 0.004), rng.uniform(-0.004, 0.004), 0.0))))
    created = []
    for suf, bm, mat in (("Wood", bm_w, mat_wood), ("Foliage", bm_f, mat_foliage), ("Florets", bm_fl, mat_floret)):
        if len(bm.verts) == 0: bm.free(); continue
        mesh = bpy.data.meshes.new(f"Heather_{suf}_{seed}")
        bm.to_mesh(mesh); bm.free()
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj.location = location
        if mat: obj.data.materials.append(mat)
        bpy.context.scene.collection.objects.link(obj)
        created.append(obj)
    return created


def build_sitka_root_buttress(location: Vector, radius: float, height: float, seed: int, mat_bark, mat_moss_base, mat_moss_shoot, mat_lichen):
    rng = random.Random(seed)
    bm = bmesh.new()
    n_rings, n_sides = 36, 48
    uv_layer = bm.loops.layers.uv.new("UVMap")
    rings = []
    lobe_phases = [i * (2.0 * math.pi / 5.0) + rng.uniform(-0.3, 0.3) for i in range(5)]
    for ri in range(n_rings):
        t = ri / (n_rings - 1)
        z = -0.15 + (height + 0.15) * t
        flare_env = math.exp(-max(0.0, z) * 3.0)
        taper = 1.0 - 0.18 * t
        ring = []
        for si in range(n_sides):
            ang = 2.0 * math.pi * si / n_sides
            lobe_val = sum(max(0.0, math.cos(ang - ph)) ** 4.0 for ph in lobe_phases)
            bark_fissure = 0.022 * noise.noise(Vector((math.cos(ang) * 4.8, math.sin(ang) * 4.8, z * 4.0 + seed)))
            r = radius * taper * (1.0 + 0.88 * flare_env * (0.35 + 0.78 * lobe_val)) + bark_fissure
            ring.append(bm.verts.new(Vector((r * math.cos(ang), r * math.sin(ang), z))))
        rings.append(ring)
    for ri in range(n_rings - 1):
        t0, t1 = ri / (n_rings - 1), (ri + 1) / (n_rings - 1)
        for si in range(n_sides):
            sn = (si + 1) % n_sides
            f = bm.faces.new((rings[ri][si], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][si]))
            f.smooth = True
            for lp, uv in zip(f.loops, ((si / n_sides * 2.5, t0 * 3.5), ((si + 1) / n_sides * 2.5, t0 * 3.5), ((si + 1) / n_sides * 2.5, t1 * 3.5), (si / n_sides * 2.5, t1 * 3.5))):
                lp[uv_layer].uv = uv
    mesh = bpy.data.meshes.new(f"SitkaButtress_{seed}")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    obj.location = location
    if mat_bark: obj.data.materials.append(mat_bark)
    bpy.context.scene.collection.objects.link(obj)
    created = [obj]

    if mat_moss_shoot:
        for ph in lobe_phases[:4]:
            m_pos = location + Vector((math.cos(ph) * radius * 1.12, math.sin(ph) * radius * 1.12, 0.02))
            created += build_moss_cushion_3d(m_pos, 0.24, 0.09, "feather", seed + int(ph * 10), mat_moss_base, mat_moss_shoot, shoot_count=1200)
    if mat_lichen:
        bm_l = bmesh.new()
        # Organic multi-lobe ruffled foliose lichen rosettes (Parmelia saxatilis — 18 jagged perimeter lobes, NOT 8-gons!)
        for _ in range(28):
            ang = rng.uniform(-math.pi * 0.65, math.pi * 0.65)
            lz = rng.uniform(0.32, 1.65)
            lr = radius * (1.0 + 0.35 * math.exp(-lz * 3.0)) + 0.004
            nrm = Vector((math.cos(ang), math.sin(ang), 0.0))
            pos = Vector((lr * math.cos(ang), lr * math.sin(ang), lz))
            upv = Vector((0, 0, 1))
            side = upv.cross(nrm).normalized()
            rad_l = rng.uniform(0.014, 0.036)
            vc = bm_l.verts.new(pos + nrm * 0.001)
            n_lobes = 18
            ring_v = []
            for k in range(n_lobes):
                a = 2.0 * math.pi * k / n_lobes
                rr = rad_l * (0.65 + 0.45 * math.sin(k * 2.5 + lz * 9.0) * rng.uniform(0.7, 1.2))
                lift = 0.001 + 0.005 * (k % 2)
                ring_v.append(bm_l.verts.new(pos + (side * math.cos(a) + upv * math.sin(a)) * rr + nrm * lift))
            for k in range(n_lobes):
                try:
                    f = bm_l.faces.new((vc, ring_v[k], ring_v[(k + 1) % n_lobes])); f.smooth = True
                except ValueError: pass
        mesh_l = bpy.data.meshes.new(f"Lichen_{seed}")
        bm_l.to_mesh(mesh_l); bm_l.free()
        obj_l = bpy.data.objects.new(mesh_l.name, mesh_l)
        obj_l.location = location
        obj_l.data.materials.append(mat_lichen)
        bpy.context.scene.collection.objects.link(obj_l)
        created.append(obj_l)
    return created


def scatter_3d_raindrops(points: list, mat_drop, max_drops: int = 380, seed: int = 99):
    if not points:
        return None
    rng = random.Random(seed)
    pts = list(points); rng.shuffle(pts); pts = pts[:max_drops]
    bm = bmesh.new()
    for p in pts:
        r = rng.uniform(0.0014, 0.0032)
        mat = Matrix.Translation(p - Vector((0, 0, r * 0.6))) @ Matrix.Diagonal((r, r, r * 1.28, 1.0))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0, matrix=mat)
    mesh = bpy.data.meshes.new(f"Raindrops3D_{seed}")
    bm.to_mesh(mesh); bm.free()
    obj = bpy.data.objects.new(mesh.name, mesh)
    obj.data.materials.append(mat_drop)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def import_gltf_normalized(path: Path, target_height: float = 0.85, location: Vector = Vector((0, 0, 0)), rot_z: float = 0.0, keep_lod0_only: bool = True):
    if not path.exists():
        print(f"[IMPORT MISS] {path}")
        return []
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new_objs = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new_objs if o.type == "MESH"]
    if keep_lod0_only and len(meshes) > 1:
        lod1s = [o for o in meshes if "lod1" in o.name.lower() or "lod2" in o.name.lower()]
        if lod1s and len(lod1s) < len(meshes):
            for o in lod1s:
                bpy.data.objects.remove(o, do_unlink=True)
            meshes = [o for o in meshes if o not in lod1s]
    if not meshes:
        return []
    bpy.context.view_layer.update()
    all_pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    xs, ys, zs = [p.x for p in all_pts], [p.y for p in all_pts], [p.z for p in all_pts]
    cx, cy, zmin, zmax = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), min(zs), max(zs)
    sc = target_height / max(0.01, zmax - zmin)
    root = bpy.data.objects.new(f"ImpRoot_{path.stem}", None)
    bpy.context.scene.collection.objects.link(root)
    for o in new_objs:
        if o.name in bpy.data.objects and o.parent is None:
            o.parent = root
    root.scale = (sc, sc, sc)
    root.rotation_euler = (0.0, 0.0, rot_z)
    root.location = location - Vector((cx * sc, cy * sc, zmin * sc))
    bpy.context.view_layer.update()
    return [o for o in meshes if o.name in bpy.data.objects]


# ---------------------------------------------------------------------------
# Full 3D Scottish Highland Woodland Enclosure (ZERO Blank Grey Horizon!)
# ---------------------------------------------------------------------------
def build_scottish_woodland_stage(wetness: float = 0.78, with_puddle: bool = True, with_backdrop_trees: bool = True, seed: int = 5):
    """
    Build a continuous 16 m damp Scottish peat & mossy woodland floor ringed by misty
    background Sitka trunks, bracken banks & gentle Highland mist so every render looks
    like an authentic wild field photograph rather than a floating square slab!
    """
    bm = bmesh.new()
    res = 72
    size = 16.0
    half = size * 0.5
    verts = []
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for iy in range(res + 1):
        row = []
        y = -half + size * (iy / res)
        for ix in range(res + 1):
            x = -half + size * (ix / res)
            r_dist = math.hypot(x, y)
            n1 = noise.noise(Vector((x * 0.75 + seed, y * 0.75, 0.2)))
            n2 = noise.noise(Vector((x * 2.8, y * 2.8 + seed, 1.4)))
            # Gentle rising glen bank behind the subject (y > 2.0 m) so background is natural woodland slope!
            bank = max(0.0, (y - 1.8) * 0.24) + max(0.0, (r_dist - 4.0) * 0.14)
            z = 0.048 * n1 + 0.015 * n2 + bank
            if with_puddle:
                dp = math.hypot(x - 0.52, y + 0.42)
                if dp < 0.64:
                    z -= 0.065 * math.cos((dp / 0.64) * math.pi * 0.5) ** 2
            row.append(bm.verts.new(Vector((x, y, z))))
        verts.append(row)

    for iy in range(res):
        for ix in range(res):
            f = bm.faces.new((verts[iy][ix], verts[iy][ix + 1], verts[iy + 1][ix + 1], verts[iy + 1][ix]))
            f.smooth = True
            for lp, (u, v) in zip(f.loops, ((ix / res, iy / res), ((ix + 1) / res, iy / res), ((ix + 1) / res, (iy + 1) / res), (ix / res, (iy + 1) / res))):
                lp[uv_layer].uv = (u, v)

    mesh = bpy.data.meshes.new("ForestFloor")
    bm.to_mesh(mesh); bm.free()
    floor = bpy.data.objects.new("ForestFloor", mesh)
    tex_dir = PH_TEX / "forest_floor" if (PH_TEX / "forest_floor").exists() else (MARSO_V2 / "scottish_floor_seamless")
    floor.data.materials.append(make_pbr_texture_shader("Mat_ForestFloor", tex_dir, uv_scale=8.5, wetness=wetness, disp_scale=0.025, is_porous_peat=True))
    bpy.context.scene.collection.objects.link(floor)
    created = [floor]

    if with_puddle:
        bpy.ops.mesh.primitive_plane_add(size=1.25, location=(0.52, -0.42, -0.016))
        pud = bpy.context.active_object
        pud.name = "RainPuddle"
        mat_p = bpy.data.materials.new("Mat_RainPuddle")
        mat_p.use_nodes = True
        bsdf = mat_p.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (0.005, 0.006, 0.005, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.02
        set_inp(bsdf, ["IOR"], 1.333)
        set_inp(bsdf, ["Specular IOR Level"], 0.65)
        pud.data.materials.append(mat_p)
        created.append(pud)

    # Dense fallen brown spruce needles, birch twigs & dead oak/bracken litter in foreground 3.5 m!
    rng = random.Random(seed + 101)
    bm_lit = bmesh.new()
    for _ in range(3200):
        lx, ly = rng.uniform(-2.1, 2.1), rng.uniform(-1.9, 2.3)
        bank = max(0.0, (ly - 1.8) * 0.24)
        lz = 0.048 * noise.noise(Vector((lx * 0.75 + seed, ly * 0.75, 0.2))) + bank + 0.006
        la = rng.uniform(0, 2 * math.pi)
        ll = rng.uniform(0.020, 0.075)
        lw = rng.uniform(0.0014, 0.0036)
        d = Vector((math.cos(la), math.sin(la), rng.uniform(-0.08, 0.16))).normalized()
        s = Vector((-math.sin(la), math.cos(la), 0.0))
        p = Vector((lx, ly, lz))
        try:
            bm_lit.faces.new((bm_lit.verts.new(p), bm_lit.verts.new(p + d * (ll * 0.5) + s * lw), bm_lit.verts.new(p + d * ll), bm_lit.verts.new(p + d * (ll * 0.5) - s * lw)))
        except ValueError: pass
    mesh_lit = bpy.data.meshes.new("ForestNeedleLitter")
    bm_lit.to_mesh(mesh_lit); bm_lit.free()
    obj_lit = bpy.data.objects.new("ForestNeedleLitter", mesh_lit)
    obj_lit.data.materials.append(make_botanical_shader("Mat_Litter", (0.085, 0.048, 0.024), roughness=0.58, wetness=wetness * 0.6, translucency=0.0, sss_weight=0.0))
    bpy.context.scene.collection.objects.link(obj_lit)
    created.append(obj_lit)

    # Out-of-focus background Scottish Sitka woodland trunks with real UV-mapped fissured bark & root flare (ZERO smooth grey tubes!)
    if with_backdrop_trees:
        bark_dir = PH_TEX / "knotted_pine_bark" if (PH_TEX / "knotted_pine_bark").exists() else MARSO_V2 / "sitka_bark_seamless"
        mat_bg_bark = make_pbr_texture_shader("Mat_BgBarkPBR", bark_dir, uv_scale=2.5, wetness=wetness * 0.85, disp_scale=0.018)
        bm_bg = bmesh.new()
        uv_bg = bm_bg.loops.layers.uv.new("UVMap")
        for ti in range(28):
            tx = rng.uniform(-6.5, 6.5)
            ty = rng.uniform(3.4, 9.8)
            tr = rng.uniform(0.16, 0.34)
            z0 = max(0.0, (ty - 1.8) * 0.24) - 0.25
            n_r, n_s = 12, 16
            rings_t = []
            lean_x = rng.uniform(-0.04, 0.04)
            for ri in range(n_r):
                t = ri / (n_r - 1)
                zz = z0 + t * 6.5
                fl = 1.0 + 0.55 * math.exp(-max(0.0, zz - z0) * 1.8)
                ring_v = []
                for si in range(n_s):
                    ang = 2.0 * math.pi * si / n_s
                    fiss = 0.016 * noise.noise(Vector((math.cos(ang) * 3.5 + ti, math.sin(ang) * 3.5, zz * 2.4)))
                    rr = tr * (1.0 - 0.16 * t) * fl + fiss
                    ring_v.append(bm_bg.verts.new(Vector((tx + lean_x * t + rr * math.cos(ang), ty + rr * math.sin(ang), zz))))
                rings_t.append(ring_v)
            for ri in range(n_r - 1):
                for si in range(n_s):
                    sn = (si + 1) % n_s
                    f = bm_bg.faces.new((rings_t[ri][si], rings_t[ri][sn], rings_t[ri + 1][sn], rings_t[ri + 1][si]))
                    f.smooth = True
                    for lp, uv in zip(f.loops, ((si / n_s * 2.0, ri / n_r * 4.0), ((si + 1) / n_s * 2.0, ri / n_r * 4.0), ((si + 1) / n_s * 2.0, (ri + 1) / n_r * 4.0), (si / n_s * 2.0, (ri + 1) / n_r * 4.0))):
                        lp[uv_bg].uv = uv
            # Add dead bare lower spruce branch stubs on background trunks for realistic woodland silhouettes!
            for _ in range(rng.randint(3, 6)):
                bz = z0 + rng.uniform(0.9, 3.8)
                ba = rng.uniform(0, 2 * math.pi)
                bd = Vector((math.cos(ba), math.sin(ba), rng.uniform(-0.45, -0.10))).normalized()
                b_org = Vector((tx, ty, bz))
                add_tube_along_points(bm_bg, [b_org, b_org + bd * rng.uniform(0.45, 1.15)], [0.022, 0.004], sides=4)
        m_bg = bpy.data.meshes.new("BgSitkaTrunks")
        bm_bg.to_mesh(m_bg); bm_bg.free()
        o_bg = bpy.data.objects.new("BgSitkaTrunks", m_bg)
        o_bg.data.materials.append(mat_bg_bark)
        bpy.context.scene.collection.objects.link(o_bg)
        created.append(o_bg)

    return created


# ---------------------------------------------------------------------------
# Lighting Rigs & Multi-View Cameras (4 Stress Tests + Tack-Sharp Macro + Silhouette)
# ---------------------------------------------------------------------------
def aim_at(obj, target: Vector):
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def set_world_lighting(mode: str, volumetric_mist: bool = False):
    sc = bpy.context.scene
    if not sc.world:
        sc.world = bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    nt = sc.world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])

    if mode == "overcast":
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.024, 0.032, 0.028, 1.0)
        e_mid = ramp.color_ramp.elements.new(0.42)
        e_mid.color = (0.18, 0.22, 0.26, 1.0)
        ramp.color_ramp.elements[-1].position = 0.90
        ramp.color_ramp.elements[-1].color = (0.64, 0.72, 0.84, 1.0)
        bg.inputs["Strength"].default_value = 1.85
        bpy.ops.object.light_add(type="AREA", location=(-2.4, -1.8, 4.4))
        l = bpy.context.active_object
        l.data.energy = 320.0
        l.data.size = 3.5
        l.data.color = (0.88, 0.94, 1.0)
        l.rotation_euler = (math.radians(32), math.radians(-26), 0)
    elif mode == "porch_2700k":
        ramp.color_ramp.elements[0].color = (0.012, 0.016, 0.024, 1.0)
        ramp.color_ramp.elements[-1].color = (0.12, 0.16, 0.25, 1.0)
        bg.inputs["Strength"].default_value = 1.05
        bpy.ops.object.light_add(type="POINT", location=(-1.45, 0.95, 1.35))
        l = bpy.context.active_object
        l.data.energy = 260.0
        l.data.shadow_soft_size = 0.16
        l.data.color = (1.0, 0.62, 0.26)
    elif mode == "headlight_grazing":
        ramp.color_ramp.elements[0].color = (0.010, 0.014, 0.022, 1.0)
        ramp.color_ramp.elements[-1].color = (0.10, 0.14, 0.20, 1.0)
        bg.inputs["Strength"].default_value = 0.80
        bpy.ops.object.light_add(type="SPOT", location=(-3.1, -1.2, 0.78))
        l = bpy.context.active_object
        l.data.energy = 820.0
        l.data.spot_size = math.radians(42.0)
        l.data.spot_blend = 0.35
        l.data.shadow_soft_size = 0.08
        l.data.color = (0.94, 0.97, 1.0)
        aim_at(l, Vector((0.0, 0.0, 0.42)))
    elif mode == "sunbreak_backlight":
        ramp.color_ramp.elements[0].color = (0.032, 0.038, 0.035, 1.0)
        ramp.color_ramp.elements[-1].color = (0.34, 0.42, 0.56, 1.0)
        bg.inputs["Strength"].default_value = 1.15
        bpy.ops.object.light_add(type="SUN", location=(0, 3, 2))
        l = bpy.context.active_object
        l.data.energy = 5.2
        l.data.angle = math.radians(1.6)
        l.data.color = (1.0, 0.76, 0.44)
        aim_at(l, Vector((0.0, -2.5, -0.75)))
    elif mode == "silhouette_mono":
        ramp.color_ramp.elements[0].color = (0.88, 0.88, 0.88, 1.0)
        ramp.color_ramp.elements[-1].color = (0.96, 0.96, 0.96, 1.0)
        bg.inputs["Strength"].default_value = 1.4

    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Bounded 14 m x 14 m x 6 m local Highland mist volume box (NEVER infinite World volume — lets SUN rays shine cleanly!)
    old_mist = bpy.data.objects.get("HighlandMistBox")
    if old_mist:
        bpy.data.objects.remove(old_mist, do_unlink=True)
    if volumetric_mist and mode != "silhouette_mono":
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 2.2, 2.6))
        mbox = bpy.context.active_object
        mbox.name = "HighlandMistBox"
        mbox.scale = (14.0, 14.0, 6.0)
        mat_m = bpy.data.materials.new("Mat_HighlandMist")
        mat_m.use_nodes = True
        mnt = mat_m.node_tree
        mnt.nodes.clear()
        mout = mnt.nodes.new("ShaderNodeOutputMaterial")
        vol = mnt.nodes.new("ShaderNodeVolumeScatter")
        vol.inputs["Color"].default_value = (0.78, 0.84, 0.92, 1.0)
        vol.inputs["Density"].default_value = 0.036 if mode == "overcast" else 0.048
        vol.inputs["Anisotropy"].default_value = 0.64
        mnt.links.new(vol.outputs["Volume"], mout.inputs["Volume"])
        mbox.data.materials.append(mat_m)


def setup_camera(loc: Vector, target: Vector, lens_mm: float = 50.0, fstop: float = 5.6):
    cam = bpy.data.objects.get("BotanyCam")
    if not cam:
        cam_data = bpy.data.cameras.new("BotanyCam")
        cam = bpy.data.objects.new("BotanyCam", cam_data)
        bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.location = loc
    cam.data.lens = lens_mm
    cam.data.clip_start = 0.01
    cam.data.clip_end = 200.0
    cam.data.dof.use_dof = True
    cam.data.dof.focus_distance = (target - loc).length
    cam.data.dof.aperture_fstop = fstop
    aim_at(cam, target)
    return cam


def export_gsplat_mesh_pack(objs, out_npz: Path, max_tris: int = 85000):
    """Export evaluated world-space botanical triangles with TRUE species albedo (filtered for sub-cm splats!)."""
    import numpy as np
    deps = bpy.context.evaluated_depsgraph_get()
    tris_list, nrm_list, col_list, rgh_list = [], [], [], []
    skip_names = ("ForestFloor", "RainPuddle", "BgSitkaTrunks", "BgUnderstoryMounds", "HighlandMistBox")
    for obj in objs:
        if obj.type != "MESH" or any(obj.name.startswith(s) for s in skip_names):
            continue
        # Skip coarse cushion base dome so splats represent ONLY real fine botanical shoots/needles/pinnules!
        if obj.name.startswith("MossCushion_"):
            continue
        ev = obj.evaluated_get(deps)
        me = ev.to_mesh()
        if not me or len(me.polygons) == 0:
            ev.to_mesh_clear(); continue
        me.calc_loop_triangles()
        mw = obj.matrix_world

        base_c = np.array([0.06, 0.12, 0.035], dtype=np.float32)
        rgh = 0.35
        if obj.data.materials and obj.data.materials[0]:
            mat0 = obj.data.materials[0]
            if "botany_albedo" in mat0:
                base_c = np.array(list(mat0["botany_albedo"]), dtype=np.float32)
            elif mat0.use_nodes:
                bsdf = next((n for n in mat0.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf and not bsdf.inputs["Base Color"].is_linked:
                    bc = bsdf.inputs["Base Color"].default_value
                    base_c = np.array([bc[0], bc[1], bc[2]], dtype=np.float32)
        verts = np.array([(mw @ v.co)[:] for v in me.vertices], dtype=np.float32)
        if len(me.loop_triangles) == 0:
            ev.to_mesh_clear(); continue
        idx = np.array([[lt.vertices[0], lt.vertices[1], lt.vertices[2]] for lt in me.loop_triangles], dtype=np.int32)
        v3 = verts[idx]
        e1 = v3[:, 1] - v3[:, 0]
        e2 = v3[:, 2] - v3[:, 0]
        cr = np.cross(e1, e2)
        area2 = np.linalg.norm(cr, axis=1)
        # Filter out degenerate OR oversized (>15 cm^2) triangles so no giant splat disc ever appears!
        valid = (area2 > 1e-10) & (area2 < 0.003)
        if not np.any(valid):
            ev.to_mesh_clear(); continue
        v3 = v3[valid]
        nrm = cr[valid] / area2[valid, None]
        cols = np.repeat(base_c[None, :], len(v3), axis=0)
        vcol_layer = me.color_attributes.active_color if hasattr(me, "color_attributes") else None
        if vcol_layer and vcol_layer.domain == "CORNER":
            try:
                raw_c = np.empty(len(me.loops) * 4, dtype=np.float32)
                vcol_layer.data.foreach_get("color", raw_c)
                raw_c = raw_c.reshape(-1, 4)[:, :3]
                lidx = np.array([[lt.loops[0], lt.loops[1], lt.loops[2]] for lt in me.loop_triangles], dtype=np.int32)[valid]
                cols = np.clip(cols * raw_c[lidx].mean(axis=1), 0.004, 1.0)
            except Exception:
                pass
        tris_list.append(v3); nrm_list.append(nrm.astype(np.float32)); col_list.append(cols.astype(np.float32))
        rgh_list.append(np.full(len(v3), rgh, dtype=np.float32))
        ev.to_mesh_clear()

    if not tris_list:
        return 0
    tris = np.concatenate(tris_list, axis=0)
    nrms = np.concatenate(nrm_list, axis=0)
    cols = np.concatenate(col_list, axis=0)
    rghs = np.concatenate(rgh_list, axis=0)
    if len(tris) > max_tris:
        sel = np.linspace(0, len(tris) - 1, max_tris, dtype=np.int64)
        tris, nrms, cols, rghs = tris[sel], nrms[sel], cols[sel], rghs[sel]
    np.savez_compressed(out_npz, tris=tris, normals=nrms, albedo=cols, roughness=rghs)
    return int(len(tris))


# ---------------------------------------------------------------------------
# Experiment Scene Builder (Supports all S1..S6 subjects & F01..F12 methods!)
# ---------------------------------------------------------------------------
def build_experiment(cfg: dict):
    clear_scene()
    setup_cycles(
        samples=int(cfg.get("samples", 72)),
        res_x=int(cfg.get("res_x", 960)),
        res_y=int(cfg.get("res_y", 720)),
        use_denoise=True,
    )

    subject = cfg["subject"]
    method = cfg["method"]
    wetness = float(cfg.get("wetness", 0.80))
    translucency = float(cfg.get("translucency", 0.18))
    sss_weight = float(cfg.get("sss_weight", 0.22))
    glaucous = float(cfg.get("glaucous", 0.42))
    seed = int(cfg.get("seed", 42))
    droplets = bool(cfg.get("droplets", True))
    density = float(cfg.get("density", 1.0))
    wind_bend = float(cfg.get("wind_bend", 0.0))
    microflake = bool(cfg.get("microflake_vol", False))
    senescence = float(cfg.get("senescence", 0.0))

    # Rich, real-photo-calibrated Scottish botanical shaders (matched to wild UK/Scotland photos!)
    b_rgb = (0.058 + 0.10 * senescence, 0.135 - 0.05 * senescence, 0.028)
    mat_buckler = make_botanical_shader("Mat_Buckler", b_rgb, (0.18, 0.42, 0.05), roughness=0.28, wetness=wetness, translucency=translucency, sss_weight=sss_weight, use_vcol=True)
    mat_lady = make_botanical_shader("Mat_LadyFern", (0.082, 0.175, 0.036), (0.24, 0.48, 0.07), roughness=0.34, wetness=wetness, translucency=translucency * 1.2, sss_weight=sss_weight * 1.15, use_vcol=True)
    mat_bracken = make_botanical_shader("Mat_Bracken", (0.20, 0.088, 0.028), (0.32, 0.14, 0.03), roughness=0.52, wetness=wetness * 0.72, translucency=translucency * 0.65, sss_weight=sss_weight * 0.5, use_vcol=True)
    mat_dead = make_botanical_shader("Mat_DeadFrond", (0.082, 0.044, 0.020), roughness=0.62, wetness=wetness * 0.75, translucency=0.02, sss_weight=0.0, use_vcol=True)
    mat_stipe = make_botanical_shader("Mat_Stipe", (0.068, 0.054, 0.026), roughness=0.38, wetness=wetness, translucency=0.02, sss_weight=0.05)
    mat_sitka_needle = make_botanical_shader("Mat_SitkaNeedle", (0.034, 0.088, 0.038), (0.10, 0.25, 0.07), roughness=0.26, wetness=wetness, translucency=translucency * 0.60, sss_weight=sss_weight * 0.80, glaucous=glaucous, use_vcol=True, microflake_vol=microflake)
    mat_bark = make_pbr_texture_shader("Mat_SitkaBark", PH_TEX / "knotted_pine_bark" if (PH_TEX / "knotted_pine_bark").exists() else MARSO_V2 / "sitka_bark_seamless", uv_scale=2.2, wetness=wetness, disp_scale=0.024)
    # Moss base uses real mossy wood/fern PBR so ZERO grey plastic can ever peek through!
    moss_tex = PH_TEX / "moss_wood" if (PH_TEX / "moss_wood").exists() else MARSO_V1 / "scottish_fern_moss"
    mat_moss_base = make_pbr_texture_shader("Mat_MossBase", moss_tex, uv_scale=2.5, wetness=wetness * 0.65, disp_scale=0.015, is_porous_peat=True)
    mat_moss_shoot = make_botanical_shader("Mat_MossShoot", (0.115, 0.195, 0.024), (0.24, 0.42, 0.05), roughness=0.52, wetness=wetness * 0.70, translucency=0.14, sss_weight=0.24, sheen=0.45, use_vcol=True, microflake_vol=microflake)
    mat_sphagnum = make_botanical_shader("Mat_Sphagnum", (0.175, 0.185, 0.038), (0.30, 0.36, 0.07), roughness=0.40, wetness=min(1.0, wetness * 1.10), translucency=0.18, sss_weight=0.30, sheen=0.30, use_vcol=True, microflake_vol=microflake)
    mat_grass = make_botanical_shader("Mat_Molinia", (0.155, 0.140, 0.052), (0.28, 0.25, 0.08), roughness=0.38, wetness=wetness, translucency=translucency * 0.9, sss_weight=sss_weight * 0.8, use_vcol=True)
    mat_heather_f = make_botanical_shader("Mat_HeatherLeaf", (0.042, 0.068, 0.028), roughness=0.48, wetness=wetness * 0.72, translucency=0.06, sss_weight=0.10)
    mat_heather_fl = make_botanical_shader("Mat_HeatherFloret", (0.18, 0.095, 0.125), roughness=0.55, wetness=wetness * 0.6, translucency=0.12, sss_weight=0.18)
    mat_lichen = make_botanical_shader("Mat_Lichen", (0.22, 0.24, 0.21), roughness=0.78, wetness=wetness * 0.4, translucency=0.04, sss_weight=0.08, sheen=0.35)
    mat_drop = make_water_droplet_shader()

    hero_objs = []
    drop_pts = []
    with_bg = (subject != "S3_overhang_bough_sky")
    floor_objs = build_scottish_woodland_stage(wetness=wetness, with_puddle=(subject in ("full_transect", "S6_full_foreground_bank")), with_backdrop_trees=with_bg, seed=seed)

    cam_loc = Vector((0.0, -1.65, 0.78)); cam_tgt = Vector((0.0, 0.0, 0.36))
    macro_loc = Vector((0.28, -0.58, 0.44)); macro_tgt = Vector((0.05, -0.05, 0.32))

    # Normalize subject aliases (support both S1..S6 and friendly names)
    sub_map = {
        "S1_buckler_fern": "broad_buckler_fern",
        "S2_sitka_sapling": "sitka_spruce_sapling",
        "S3_overhang_bough_sky": "overhang_bough",
        "S4_moss_rock_duff": "moss_cushion",
        "S5_bracken_tussock_mix": "autumn_bracken",
        "S6_full_foreground_bank": "full_transect",
    }
    subj = sub_map.get(subject, subject)

    if subj == "broad_buckler_fern":
        if method == "herbarium_marso":
            mat_h = make_herbarium_specimen_shader("Mat_HerbFern", MARSO_V2 / "lady_fern_frond_specimen", wetness=wetness, translucency=translucency)
            hero_objs += build_herbarium_fern_crown(Vector((0, 0, 0.02)), scale=1.08, seed=seed, mat_herb=mat_h, n_fronds=int(15 * density))
            hero_objs += build_moss_cushion_3d(Vector((-0.26, 0.14, 0.01)), 0.26, 0.09, "feather", seed + 2, mat_moss_base, mat_moss_shoot, shoot_count=1800)
        elif method == "polyhaven_scan":
            hero_objs += import_gltf_normalized(PH_MODELS / "fern_02/fern_02_2k.gltf", target_height=0.70, location=Vector((0, 0, 0.01)))
            hero_objs += build_moss_cushion_3d(Vector((-0.26, 0.14, 0.01)), 0.24, 0.08, "feather", seed + 2, mat_moss_base, mat_moss_shoot, shoot_count=1400)
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "fal_trellis":
            hero_objs += import_gltf_normalized(API_3D / "fal_trellis/broad_buckler_fern.glb", target_height=0.70, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "fal_hunyuan":
            hero_objs += import_gltf_normalized(API_3D / "fal_hunyuan/broad_buckler_fern.glb", target_height=0.70, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "hybrid_proc_cc0":
            hero_objs += build_fern_crown("broad_buckler", Vector((0, 0, 0.02)), scale=1.05, seed=seed, mat_frond=mat_buckler, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=13, n_dead=5, wind_bend=wind_bend, drop_points=drop_pts)
            hero_objs += build_moss_cushion_3d(Vector((-0.26, 0.14, 0.01)), 0.26, 0.09, "feather", seed + 2, mat_moss_base, mat_moss_shoot, shoot_count=2200)
            if (VALLEY_DIR / "bent-1.glb").exists():
                hero_objs += import_gltf_normalized(VALLEY_DIR / "bent-1.glb", target_height=0.38, location=Vector((0.36, -0.18, 0.0)))
            if (PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf").exists():
                hero_objs += import_gltf_normalized(PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf", target_height=0.22, location=Vector((-0.38, 0.22, -0.02)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        else:  # procedural_3d / default
            hero_objs += build_fern_crown("broad_buckler", Vector((0, 0, 0.02)), scale=1.08, seed=seed, mat_frond=mat_buckler, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=int(14 * density), n_dead=5, wind_bend=wind_bend, drop_points=drop_pts)
            hero_objs += build_moss_cushion_3d(Vector((-0.26, 0.16, 0.01)), 0.26, 0.09, "feather", seed + 2, mat_moss_base, mat_moss_shoot, shoot_count=2000)
        cam_loc = Vector((0.0, -1.50, 0.80)); cam_tgt = Vector((0.0, 0.0, 0.30))
        macro_loc = Vector((0.30, -0.52, 0.46)); macro_tgt = Vector((0.10, -0.10, 0.28))

    elif subj == "lady_fern":
        hero_objs += build_fern_crown("lady_fern", Vector((0, 0, 0.02)), scale=1.05, seed=seed, mat_frond=mat_lady, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=int(15 * density), n_dead=4, wind_bend=wind_bend, drop_points=drop_pts)
        hero_objs += build_moss_cushion_3d(Vector((0.26, 0.16, 0.01)), 0.24, 0.08, "feather", seed + 3, mat_moss_base, mat_moss_shoot, shoot_count=1800)
        cam_loc = Vector((0.0, -1.48, 0.80)); cam_tgt = Vector((0.0, 0.0, 0.32))
        macro_loc = Vector((0.28, -0.48, 0.46)); macro_tgt = Vector((0.08, -0.08, 0.30))

    elif subj == "sitka_spruce_sapling":
        if method == "polyhaven_scan":
            hero_objs += import_gltf_normalized(PH_MODELS / "fir_tree_01/fir_tree_01_2k.gltf", target_height=1.72, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "fal_hunyuan":
            hero_objs += import_gltf_normalized(API_3D / "fal_hunyuan/sitka_spruce_sapling.glb", target_height=1.65, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "fal_trellis":
            hero_objs += import_gltf_normalized(API_3D / "fal_trellis/sitka_spruce_sapling.glb", target_height=1.65, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        else:
            hero_objs += build_sitka_spruce_sapling(
                Vector((0, 0, 0.01)), height=1.68, seed=seed,
                mat_bark=mat_bark, mat_needle=mat_sitka_needle, mat_dead_twig=mat_dead,
                use_mtree=(method == "mtree_3d_needles"), needle_density=density, wind_bend=wind_bend, drop_points=drop_pts
            )
            hero_objs += build_moss_cushion_3d(Vector((-0.30, -0.14, 0.01)), 0.30, 0.10, "feather", seed + 4, mat_moss_base, mat_moss_shoot, shoot_count=2000)
            hero_objs += build_fern_crown("broad_buckler", Vector((0.46, 0.10, 0.01)), scale=0.65, seed=seed + 9, mat_frond=mat_buckler, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=7, n_dead=2)
        cam_loc = Vector((0.0, -2.45, 0.98)); cam_tgt = Vector((0.0, 0.0, 0.80))
        macro_loc = Vector((0.36, -0.78, 0.86)); macro_tgt = Vector((0.16, -0.22, 0.80))

    elif subj == "overhang_bough":
        hero_objs += build_overhanging_sitka_bough(Vector((0.0, 0.0, 1.35)), length=2.2, seed=seed, mat_bark=mat_bark, mat_needle=mat_sitka_needle, mat_dead=mat_dead, density=density, drop_points=drop_pts)
        cam_loc = Vector((0.0, -1.75, 0.95)); cam_tgt = Vector((0.05, 0.0, 1.28))
        macro_loc = Vector((0.28, -0.62, 1.15)); macro_tgt = Vector((0.08, -0.10, 1.22))

    elif subj == "moss_cushion":
        if method == "procedural_sphagnum":
            hero_objs += build_moss_cushion_3d(Vector((0, 0, 0.01)), 0.34, 0.13, "sphagnum", seed, mat_moss_base, mat_sphagnum, shoot_count=int(3600 * density))
            hero_objs += build_moss_cushion_3d(Vector((0.28, 0.12, 0.01)), 0.24, 0.09, "feather", seed + 1, mat_moss_base, mat_moss_shoot, shoot_count=int(2400 * density))
        elif method == "polyhaven_scan":
            hero_objs += import_gltf_normalized(PH_MODELS / "moss_01/moss_01_2k.gltf", target_height=0.22, location=Vector((0, 0, 0.01)))
            hero_objs += import_gltf_normalized(PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf", target_height=0.26, location=Vector((0.24, 0.10, -0.02)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=0.06)
        elif method == "fal_trellis":
            hero_objs += import_gltf_normalized(API_3D / "fal_trellis/feather_moss_cushion.glb", target_height=0.28, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=0.06)
        elif method == "fal_hunyuan":
            hero_objs += import_gltf_normalized(API_3D / "fal_hunyuan/feather_moss_cushion.glb", target_height=0.28, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=0.06)
        else:  # procedural_feather / hybrid
            hero_objs += build_moss_cushion_3d(Vector((0, 0, 0.01)), 0.36, 0.14, "feather", seed, mat_moss_base, mat_moss_shoot, shoot_count=int(4200 * density))
            hero_objs += build_moss_cushion_3d(Vector((0.30, 0.14, 0.01)), 0.26, 0.10, "sphagnum", seed + 1, mat_moss_base, mat_sphagnum, shoot_count=int(2400 * density))
            if (PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf").exists():
                hero_objs += import_gltf_normalized(PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf", target_height=0.24, location=Vector((-0.34, 0.16, -0.02)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=0.06)
        cam_loc = Vector((0.0, -0.92, 0.50)); cam_tgt = Vector((0.0, 0.0, 0.10))
        macro_loc = Vector((0.16, -0.34, 0.24)); macro_tgt = Vector((0.02, -0.02, 0.11))

    elif subj == "autumn_bracken":
        if method == "fal_trellis":
            hero_objs += import_gltf_normalized(API_3D / "fal_trellis/autumn_bracken.glb", target_height=0.82, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "fal_hunyuan":
            hero_objs += import_gltf_normalized(API_3D / "fal_hunyuan/autumn_bracken.glb", target_height=0.82, location=Vector((0, 0, 0.01)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        elif method == "valley_cc0":
            for gname, gloc, grot in (("bent-1.glb", Vector((-0.18, 0.0, 0.0)), 0.2), ("red-fescue-1.glb", Vector((0.20, -0.08, 0.0)), 1.3), ("yorkshire-fog-1.glb", Vector((0.04, 0.18, 0.0)), 2.1), ("sedge-1.glb", Vector((-0.02, -0.18, 0.0)), 0.8)):
                if (VALLEY_DIR / gname).exists():
                    hero_objs += import_gltf_normalized(VALLEY_DIR / gname, target_height=0.52, location=gloc, rot_z=grot)
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        else:
            hero_objs += build_fern_crown("bracken_autumn", Vector((0, 0, 0.02)), scale=1.05, seed=seed, mat_frond=mat_bracken, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=int(10 * density), n_dead=6, wind_bend=wind_bend, drop_points=drop_pts)
            hero_objs += build_molinia_grass_tussock(Vector((-0.32, -0.14, 0.01)), scale=0.98, seed=seed + 5, mat_blade=mat_grass, n_blades=220, autumn_straw=0.72, wind_bend=wind_bend)
            hero_objs += build_heather_shrub(Vector((0.36, 0.16, 0.01)), scale=0.95, seed=seed + 6, mat_wood=mat_stipe, mat_foliage=mat_heather_f, mat_floret=mat_heather_fl)
            if (VALLEY_DIR / "bent-1.glb").exists():
                hero_objs += import_gltf_normalized(VALLEY_DIR / "bent-1.glb", target_height=0.44, location=Vector((0.24, -0.22, 0.0)))
            upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        cam_loc = Vector((0.0, -1.72, 0.90)); cam_tgt = Vector((0.0, 0.0, 0.40))
        macro_loc = Vector((0.30, -0.56, 0.58)); macro_tgt = Vector((0.06, -0.06, 0.44))

    elif subj == "heather_shrub":
        if method == "fal_hunyuan":
            hero_objs += import_gltf_normalized(API_3D / "fal_hunyuan/highland_heather_shrub.glb", target_height=0.58, location=Vector((0, 0, 0.01)))
        elif method == "fal_trellis":
            hero_objs += import_gltf_normalized(API_3D / "fal_trellis/highland_heather_shrub.glb", target_height=0.58, location=Vector((0, 0, 0.01)))
        else:
            hero_objs += build_heather_shrub(Vector((0, 0, 0.01)), scale=1.12, seed=seed, mat_wood=mat_stipe, mat_foliage=mat_heather_f, mat_floret=mat_heather_fl)
            hero_objs += build_moss_cushion_3d(Vector((-0.22, 0.10, 0.01)), 0.24, 0.09, "sphagnum", seed + 1, mat_moss_base, mat_sphagnum, shoot_count=1800)
        upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=0.08)
        cam_loc = Vector((0.0, -1.25, 0.62)); cam_tgt = Vector((0.0, 0.0, 0.24))
        macro_loc = Vector((0.20, -0.40, 0.34)); macro_tgt = Vector((0.04, -0.04, 0.22))

    elif subj == "sitka_bark_buttress":
        if method == "fal_trellis":
            hero_objs += import_gltf_normalized(API_3D / "fal_trellis/mossy_sitka_buttress.glb", target_height=1.6, location=Vector((0, 0.1, 0.0)))
        elif method == "fal_hunyuan":
            hero_objs += import_gltf_normalized(API_3D / "fal_hunyuan/mossy_sitka_buttress.glb", target_height=1.6, location=Vector((0, 0.1, 0.0)))
        else:
            hero_objs += build_sitka_root_buttress(Vector((0, 0.15, 0.0)), radius=0.36, height=2.4, seed=seed, mat_bark=mat_bark, mat_moss_base=mat_moss_base, mat_moss_shoot=mat_moss_shoot, mat_lichen=mat_lichen)
        hero_objs += build_fern_crown("broad_buckler", Vector((-0.52, -0.26, 0.02)), scale=0.78, seed=seed + 5, mat_frond=mat_buckler, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=8, n_dead=3, drop_points=drop_pts)
        upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)
        cam_loc = Vector((0.0, -2.10, 0.88)); cam_tgt = Vector((0.0, 0.0, 0.60))
        macro_loc = Vector((0.18, -0.80, 0.68)); macro_tgt = Vector((0.02, -0.16, 0.62))

    elif subj == "full_transect":
        # FULL 7-LAYER NORTHERN BRITAIN WOODLAND TRANSECT (v2 — lush, dense, photo-calibrated!)
        hero_objs += build_sitka_root_buttress(Vector((-0.94, 0.45, 0.0)), radius=0.35, height=2.8, seed=seed, mat_bark=mat_bark, mat_moss_base=mat_moss_base, mat_moss_shoot=mat_moss_shoot, mat_lichen=mat_lichen)
        hero_objs += build_sitka_spruce_sapling(
            Vector((0.86, 0.56, 0.01)), height=1.60, seed=seed + 10,
            mat_bark=mat_bark, mat_needle=mat_sitka_needle, mat_dead_twig=mat_dead,
            use_mtree=(method in ("mtree_3d_needles", "mtree_hybrid_transect")), needle_density=density * 0.90, wind_bend=wind_bend, drop_points=drop_pts
        )
        hero_objs += build_fern_crown("broad_buckler", Vector((-0.52, -0.35, 0.02)), scale=0.98, seed=seed + 20, mat_frond=mat_buckler, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=12, n_dead=4, wind_bend=wind_bend, drop_points=drop_pts)
        hero_objs += build_fern_crown("lady_fern", Vector((0.04, -0.16, 0.02)), scale=0.90, seed=seed + 21, mat_frond=mat_lady, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=11, n_dead=3, wind_bend=wind_bend, drop_points=drop_pts)
        hero_objs += build_fern_crown("bracken_autumn", Vector((0.46, 0.14, 0.02)), scale=0.95, seed=seed + 22, mat_frond=mat_bracken, mat_dead=mat_dead, mat_stipe=mat_stipe, n_fronds=9, n_dead=5, wind_bend=wind_bend, drop_points=drop_pts)
        hero_objs += build_heather_shrub(Vector((-0.18, 0.56, 0.01)), scale=0.98, seed=seed + 30, mat_wood=mat_stipe, mat_foliage=mat_heather_f, mat_floret=mat_heather_fl)
        hero_objs += build_molinia_grass_tussock(Vector((0.26, -0.58, 0.01)), scale=0.86, seed=seed + 40, mat_blade=mat_grass, n_blades=190, autumn_straw=0.66, wind_bend=wind_bend)
        for gname, gloc, grot in (("bent-1.glb", Vector((-0.14, -0.64, 0.0)), 0.4), ("red-fescue-1.glb", Vector((0.72, -0.16, 0.0)), 1.9), ("yorkshire-fog-1.glb", Vector((-0.78, -0.05, 0.0)), 2.7)):
            if (VALLEY_DIR / gname).exists():
                hero_objs += import_gltf_normalized(VALLEY_DIR / gname, target_height=0.42, location=gloc, rot_z=grot)
        hero_objs += build_moss_cushion_3d(Vector((-0.24, -0.48, 0.01)), 0.28, 0.10, "feather", seed + 50, mat_moss_base, mat_moss_shoot, shoot_count=2600)
        hero_objs += build_moss_cushion_3d(Vector((0.36, -0.32, 0.01)), 0.24, 0.09, "sphagnum", seed + 51, mat_moss_base, mat_sphagnum, shoot_count=1800)
        if (PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf").exists():
            hero_objs += import_gltf_normalized(PH_MODELS / "rock_moss_set_01/rock_moss_set_01_2k.gltf", target_height=0.26, location=Vector((-0.68, -0.54, -0.03)))
        if (PH_MODELS / "dry_branches_medium_01/dry_branches_medium_01_2k.gltf").exists():
            hero_objs += import_gltf_normalized(PH_MODELS / "dry_branches_medium_01/dry_branches_medium_01_2k.gltf", target_height=0.20, location=Vector((0.08, -0.46, 0.01)), rot_z=0.6)
        upgrade_imported_materials_wet(hero_objs, wetness=wetness, translucency=translucency)

        cam_loc = Vector((0.0, -2.55, 1.02)); cam_tgt = Vector((0.0, 0.05, 0.44))
        macro_loc = Vector((-0.18, -0.90, 0.48)); macro_tgt = Vector((-0.38, -0.34, 0.24))

    if droplets and drop_pts:
        d_obj = scatter_3d_raindrops(drop_pts, mat_drop, max_drops=380, seed=seed + 77)
        if d_obj:
            hero_objs.append(d_obj)

    tri_count = sum(sum(max(1, len(p.vertices) - 2) for p in o.data.polygons) for o in hero_objs if o.type == "MESH" and o.data)
    return hero_objs, floor_objs, cam_loc, cam_tgt, macro_loc, macro_tgt, tri_count


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = json.loads(Path(args.config).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    hero_objs, floor_objs, cam_loc, cam_tgt, macro_loc, macro_tgt, tri_count = build_experiment(cfg)
    t_build = time.time() - t0
    print(f"[BUILD] {cfg['id']} ({cfg['subject']} / {cfg['method']}): {tri_count:,} tris in {t_build:.2f}s")

    views = cfg.get("views", ["overcast", "macro", "porch_2700k", "headlight_grazing", "sunbreak_backlight"])
    vol_mist = bool(cfg.get("volumetric_mist", False))
    render_times = {}

    for vname in views:
        t_v = time.time()
        if vname == "macro":
            set_world_lighting("overcast", volumetric_mist=False)
            setup_camera(macro_loc, macro_tgt, lens_mm=85.0, fstop=11.0)
        elif vname == "silhouette_mono":
            for fo in floor_objs: fo.hide_render = True
            set_world_lighting("silhouette_mono", volumetric_mist=False)
            setup_camera(cam_loc, cam_tgt, lens_mm=50.0, fstop=11.0)
        else:
            for fo in floor_objs: fo.hide_render = False
            set_world_lighting(vname, volumetric_mist=vol_mist)
            setup_camera(cam_loc, cam_tgt, lens_mm=50.0, fstop=5.6)

        bpy.context.scene.render.filepath = str(out_dir / f"{vname}.png")
        bpy.ops.render.render(write_still=True)
        render_times[vname] = round(time.time() - t_v, 2)
        if vname == "silhouette_mono":
            for fo in floor_objs: fo.hide_render = False

    gspl_tris = 0
    if cfg.get("export_gspl_pack", False):
        gspl_tris = export_gsplat_mesh_pack(hero_objs, out_dir / "gspl_source.npz")

    meta = {
        "id": cfg["id"],
        "subject": cfg["subject"],
        "method": cfg["method"],
        "family": cfg.get("family", ""),
        "tri_count": tri_count,
        "gspl_source_tris": gspl_tris,
        "build_s": round(t_build, 2),
        "render_s": render_times,
        "total_s": round(time.time() - t0, 2),
        "config": cfg,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[DONE] {cfg['id']} total={meta['total_s']}s tris={tri_count:,}")


if __name__ == "__main__":
    main()
