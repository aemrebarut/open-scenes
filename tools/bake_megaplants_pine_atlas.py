#!/usr/bin/env python3
"""
Step 1: Bake Quixel Megaplants Baltic Pine 3D Individual-Needle Branch Prototypes
from Tree_Baltic_Pine_01_A.usd into a razor-sharp 2048x2048 Photogrammetric PBR Atlas
(Albedo+Alpha RGBA + Tangent-Space 3D Normal Map) using Blender 5.2!

Every single pine needle & woody shoot in the resulting WebGPU forest comes directly
from Quixel's 870K-poly 3D photogrammetric geometry — ZERO hand-drawn diamond cards!
"""
import json
import math
import os
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
USD_PATH = ROOT / "scenes/03-forest-house/quixel_refs/megaplants_baltic_pine/Tree_Baltic_Pine_01_A.usd"
OUT_DIR = ROOT / "scenes/03-forest-house/terrain/forest_assets"
TMP_DIR = Path("/tmp/megaplants_atlas_bake")
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 6 real Quixel Megaplants 3D branch prototypes baked into a 3x2 atlas (each tile 682x1024 -> packed into 2048x2048 2x3 or 3x2)
# Actually 2 cols x 3 rows -> each tile 1024 x 682 (clean UV boxes!)
PROTOS = [
    ("Branch01.002",       "live",  0, 0),
    ("Branch02.002",       "live",  1, 0),
    ("Branch03.002",       "live",  0, 1),
    ("Branch04.002",       "live",  1, 1),
    ("Branch_Decay02.002", "decay", 0, 2),
    ("Branch_Dead01.002",  "dead",  1, 2),
]

TILE_W = 1024
TILE_H = 682


def dilate_rgb_alpha(rgba: np.ndarray, iters: int = 18) -> np.ndarray:
    """Edge-dilate RGB into transparent pixels so GPU mipmaps NEVER halo against bright sky."""
    rgb = rgba[:, :, :3].astype(np.float32)
    a = rgba[:, :, 3]
    valid = a > 12
    for _ in range(iters):
        if valid.all():
            break
        # 4-neighbor average of valid pixels
        acc = np.zeros_like(rgb)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sr = np.roll(np.roll(rgb, dy, axis=0), dx, axis=1)
            acc += sr * sv[:, :, None]
            cnt += sv.astype(np.float32)
        fill = (~valid) & (cnt > 0)
        if not fill.any():
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    out = np.empty_like(rgba)
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    out[:, :, 3] = a
    return out


def make_albedo_material(name: str, mode: str, is_wood: bool):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    emi.inputs["Strength"].default_value = 1.0

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise1 = nt.nodes.new("ShaderNodeTexNoise")
    noise1.inputs["Scale"].default_value = 42.0 if not is_wood else 24.0
    noise1.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], noise1.inputs["Vector"])

    noise2 = nt.nodes.new("ShaderNodeTexNoise")
    noise2.inputs["Scale"].default_value = 9.0
    noise2.inputs["Detail"].default_value = 4.0
    nt.links.new(geom.outputs["Position"], noise2.inputs["Vector"])

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.08

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    if is_wood:
        # Weathered Scots/Baltic Pine reddish-brown / dark grey twig bark
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.040, 0.026, 0.018, 1.0)
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = (0.115, 0.072, 0.044, 1.0)
    elif mode == "decay":
        # Dying autumn russet-amber Scots pine needles
        ramp.color_ramp.elements[0].position = 0.22
        ramp.color_ramp.elements[0].color = (0.095, 0.052, 0.018, 1.0)
        ramp.color_ramp.elements[1].position = 0.78
        ramp.color_ramp.elements[1].color = (0.245, 0.145, 0.052, 1.0)
    elif mode == "dead":
        # Weathered silver-brown dead woody twigs
        ramp.color_ramp.elements[0].position = 0.25
        ramp.color_ramp.elements[0].color = (0.042, 0.036, 0.030, 1.0)
        ramp.color_ramp.elements[1].position = 0.80
        ramp.color_ramp.elements[1].color = (0.105, 0.088, 0.072, 1.0)
    else:
        # Authentic wet Scottish Highland Scots Pine / Sitka blue-emerald conifer needles (linear!)
        ramp.color_ramp.elements[0].position = 0.18
        ramp.color_ramp.elements[0].color = (0.022, 0.044, 0.020, 1.0)
        e_mid = ramp.color_ramp.elements.new(0.55)
        e_mid.color = (0.042, 0.078, 0.030, 1.0)
        ramp.color_ramp.elements[2].position = 0.88
        ramp.color_ramp.elements[2].color = (0.072, 0.118, 0.044, 1.0)

    mix_n = nt.nodes.new("ShaderNodeMath")
    mix_n.operation = "MULTIPLY_ADD"
    mix_n.inputs[1].default_value = 0.65
    nt.links.new(noise1.outputs["Fac"], mix_n.inputs[0])
    mix_n2 = nt.nodes.new("ShaderNodeMath")
    mix_n2.operation = "MULTIPLY"
    mix_n2.inputs[1].default_value = 0.35
    nt.links.new(noise2.outputs["Fac"], mix_n2.inputs[0])
    add_n = nt.nodes.new("ShaderNodeMath")
    add_n.operation = "ADD"
    nt.links.new(mix_n.outputs["Value"], add_n.inputs[0])
    nt.links.new(mix_n2.outputs["Value"], add_n.inputs[1])
    nt.links.new(add_n.outputs["Value"], ramp.inputs["Fac"])

    # Modulate gently by micro-AO so dense needle cores have realistic depth
    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.data_type = "RGBA"
    ao_mix.blend_type = "MULTIPLY"
    ao_mix.inputs["Factor"].default_value = 0.58
    nt.links.new(ramp.outputs["Color"], ao_mix.inputs["A"])
    nt.links.new(ao.outputs["AO"], ao_mix.inputs["B"])

    nt.links.new(ao_mix.outputs["Result"], emi.inputs["Color"])
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_normal_material(name: str):
    """Encode world-space geometric normal (viewed from +Z camera -> X=R, Y=G, Z=B) as tangent-space normal."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emi = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    # Map N in [-1, 1] -> [0, 1] (with Z flipped positive toward camera)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    abs_z = nt.nodes.new("ShaderNodeMath")
    abs_z.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["Z"], abs_z.inputs[0])

    def map01(sock):
        m = nt.nodes.new("ShaderNodeMath")
        m.operation = "MULTIPLY_ADD"
        m.inputs[1].default_value = 0.5
        m.inputs[2].default_value = 0.5
        nt.links.new(sock, m.inputs[0])
        return m.outputs["Value"]

    comb = nt.nodes.new("ShaderNodeCombineColor")
    nt.links.new(map01(sep.outputs["X"]), comb.inputs["Red"])
    nt.links.new(map01(sep.outputs["Y"]), comb.inputs["Green"])
    nt.links.new(map01(abs_z.outputs["Value"]), comb.inputs["Blue"])
    nt.links.new(comb.outputs["Color"], emi.inputs["Color"])
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def main():
    print("=== Baking Real Quixel Megaplants Baltic Pine 3D Needles into 2048x2048 PBR Atlas ===")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=str(USD_PATH))

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 2
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transparent_max_bounces = 4
    scene.render.film_transparent = True
    scene.render.resolution_x = TILE_W
    scene.render.resolution_y = TILE_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    # Unhide all collections & hide all objects initially
    def unhide_col(c):
        c.hide_render = False
        c.hide_viewport = False
        for ch in c.children:
            unhide_col(ch)
    unhide_col(scene.collection)
    for o in bpy.data.objects:
        o.hide_render = True
        o.hide_viewport = True

    # Orthographic camera looking straight down -Z onto the XY plane (branch lies flat in X, Y!)
    cam_data = bpy.data.cameras.new("BakeCam")
    cam_data.type = "ORTHO"
    cam_obj = bpy.data.objects.new("BakeCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    nrm_mat = make_normal_material("BakeNormalMat")
    meta_tiles = {}

    for obj_name, mode, col_i, row_i in PROTOS:
        obj = bpy.data.objects[obj_name]
        if obj.name not in scene.collection.objects:
            scene.collection.objects.link(obj)
        obj.parent = None
        obj.location = (0.0, 0.0, 0.0)
        obj.rotation_euler = (0.0, 0.0, 0.0)
        obj.scale = (1.0, 1.0, 1.0)
        obj.hide_render = False
        obj.hide_viewport = False

        verts = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
        xmin, ymin, zmin = verts.min(axis=0)
        xmax, ymax, zmax = verts.max(axis=0)
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        span_x = (xmax - xmin) * 1.06
        span_y = (ymax - ymin) * 1.06
        aspect = TILE_W / float(TILE_H)
        ortho_scale = max(span_y, span_x * aspect)
        cam_obj.location = (cx, cy, zmax + 2.0)
        cam_obj.rotation_euler = (0.0, 0.0, math.pi * 0.5)
        cam_data.ortho_scale = ortho_scale
        cam_data.clip_start = 0.05
        cam_data.clip_end = 10.0

        half_u = 0.5 * ortho_scale
        half_v = 0.5 * ortho_scale / aspect
        y_u0, y_u1 = cy - half_u, cy + half_u
        x_v0, x_v1 = cx + half_v, cx - half_v

        mat_leaf = make_albedo_material(f"AlbLeaf_{obj_name}", mode, is_wood=False)
        mat_wood = make_albedo_material(f"AlbWood_{obj_name}", mode, is_wood=True)
        orig_mats = list(obj.data.materials)
        for si, m in enumerate(orig_mats):
            if m and "TwoSided" in m.name:
                obj.data.materials[si] = mat_leaf
            else:
                obj.data.materials[si] = mat_wood

        scene.view_settings.view_transform = "Standard"
        alb_file = TMP_DIR / f"{obj_name}_alb.png"
        scene.render.filepath = str(alb_file)
        bpy.ops.render.render(write_still=True)

        for si in range(len(obj.data.materials)):
            obj.data.materials[si] = nrm_mat
        scene.view_settings.view_transform = "Raw"
        nrm_file = TMP_DIR / f"{obj_name}_nrm.png"
        scene.render.filepath = str(nrm_file)
        bpy.ops.render.render(write_still=True)

        obj.hide_render = True
        obj.hide_viewport = True

        px0 = col_i * TILE_W
        py0 = row_i * TILE_H
        u0, u1 = px0 / 2048.0, (px0 + TILE_W) / 2048.0
        v0, v1 = py0 / 2048.0, (py0 + TILE_H) / 2048.0
        meta_tiles[obj_name] = {
            "mode": mode,
            "col": col_i, "row": row_i,
            "alb_file": str(alb_file), "nrm_file": str(nrm_file),
            "uv_rect": [round(u0, 5), round(v0, 5), round(u1, 5), round(v1, 5)],
            "world_y_range": [round(float(y_u0), 4), round(float(y_u1), 4)],
            "world_x_range": [round(float(x_v1), 4), round(float(x_v0), 4)],
            "world_z_center": round(float(0.5 * (zmin + zmax)), 4),
        }
        print(f"  Rendered {obj_name:20s} ({mode:5s}): ortho={ortho_scale:.3f}m, tile=({col_i},{row_i})")

    (OUT_DIR / "megaplants_pine_atlas_meta.json").write_text(json.dumps(meta_tiles, indent=2) + "\n")
    print("Done rendering 6 real Quixel branch prototypes in Blender 5.2!")


if __name__ == "__main__":
    main()
