#!/usr/bin/env python3
"""Benchmark Quixel Megascans Lady Fern GLTF under the EXACT same UK Epping Forest HDRI,
displaced CC0 Scottish woodland floor, Cycles AgX lighting, and 4 diagnostic cameras as Botany V2!

Used strictly as a CG reference bar alongside real wild UK photographs (the ultimate judge).
"""
import json
import math
import sys
import time
from pathlib import Path

import bpy
import mathutils
import numpy as np
from PIL import Image as PILImage

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT_DIR = Path(argv[0]).resolve() if len(argv) >= 1 else Path("scenes/03-forest-house/botany_v2/runs/ref_quixel_lady_fern").resolve()
GLTF_PATH = Path(argv[1]).resolve() if len(argv) >= 2 else Path("scenes/03-forest-house/quixel_refs/lady_fern/standard/wdvlditia_tier_1_nonUE.gltf").resolve()

ROOT = Path(__file__).resolve().parents[3]
BOT_V2 = ROOT / "scenes/03-forest-house/botany_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

# Reuse exact same CC0 woodland floor & UK HDRI from frond_v7_builder!
sys.path.insert(0, str(BOT_V2))
import frond_v7_builder as fv7


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    fv7.CFG["floor_value_mult"] = 0.58
    fv7.CFG["hdri_strength"] = 1.40
    fv7.CFG["sun_energy"] = 1.55
    fv7.CFG["samples"] = 64

    # Import Quixel Megascans GLTF
    bpy.ops.import_scene.gltf(filepath=str(GLTF_PATH))
    # Keep ONLY LOD0 (highest-detail) meshes — remove LOD1/LOD2/LOD3/Billboard duplicates!
    kept = []
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            continue
        name_u = obj.name.upper()
        if any(tag in name_u for tag in ("LOD1", "LOD2", "LOD3", "LOD4", "BILLBOARD")):
            bpy.data.objects.remove(obj, do_unlink=True)
        else:
            kept.append(obj)
    # Keep the primary hero cluster (VarA / first 1-2 LOD0 meshes) centered at origin!
    kept.sort(key=lambda o: len(o.data.polygons), reverse=True)
    hero = kept[0]
    for extra in kept[1:]:
        bpy.data.objects.remove(extra, do_unlink=True)
    hero.location = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    # Compute exact bounding box to aim cameras cleanly
    bbox = [hero.matrix_world @ mathutils.Vector(c) for c in hero.bound_box]
    xs = [p.x for p in bbox]; ys = [p.y for p in bbox]; zs = [p.z for p in bbox]
    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))
    hero.location = (-cx, -cy, -min(zs) - 0.015)
    bpy.context.view_layer.update()
    bbox = [hero.matrix_world @ mathutils.Vector(c) for c in hero.bound_box]
    xs = [p.x for p in bbox]; ys = [p.y for p in bbox]; zs = [p.z for p in bbox]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 0.4)
    top_z = max(zs)
    print(f"Quixel Hero {hero.name}: tris={len(hero.data.polygons):,}, span={span:.3f}m, height={top_z:.3f}m")

    # Ensure 2-sided alpha & translucency work cleanly in Cycles
    for mat in hero.data.materials:
        if mat and mat.use_nodes:
            mat.blend_method = "CLIP" if hasattr(mat, "blend_method") else "HASHED"

    fv7.build_woodland_floor()
    sun = fv7.setup_cycles_and_lighting()

    cam = bpy.data.objects.new("BotanyCam", bpy.data.cameras.new("BotanyCam"))
    bpy.context.collection.objects.link(cam); bpy.context.scene.camera = cam

    # 1. Hero Woodland View
    fv7.aim_camera(cam, loc=(span * 0.52, -span * 0.62, top_z * 1.65 + 0.30), target=(0.0, 0.0, top_z * 0.35), lens=42.0, fstop=5.6)
    bpy.context.scene.render.filepath = str(OUT_DIR / "hero_woodland.png"); bpy.ops.render.render(write_still=True)

    # Pick a high-Z vertex in the mid-outer ring for crisp macro framing!
    verts_w = np.array([list(hero.matrix_world @ v.co) for v in hero.data.vertices])
    r_xy = np.hypot(verts_w[:, 0], verts_w[:, 1])
    cand_mask = (r_xy > span * 0.16) & (r_xy < span * 0.36)
    c_pt = verts_w[cand_mask][np.argmax(verts_w[cand_mask, 2])] if cand_mask.any() else np.array([0.15, 0.0, top_z * 0.65])
    u_vec = np.array([0.0, 0.0, 1.0])
    out_dir = np.array([c_pt[0], c_pt[1], 0.0]); out_dir /= max(np.linalg.norm(out_dir), 1e-6)
    side_dir = np.array([-out_dir[1], out_dir[0], 0.0])

    # 2. Macro Top
    fv7.aim_camera(cam, loc=c_pt + u_vec * 0.26 + out_dir * 0.04, target=c_pt, lens=80.0, fstop=8.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_top.png"); bpy.ops.render.render(write_still=True)

    # 3. Macro Backlight
    sun.rotation_euler = (math.radians(28.0), math.radians(10.0), math.radians(165.0)); sun.data.energy = 6.2
    bl = bpy.data.lights.new("Backlight", type="AREA"); bl.energy = 50.0; bl.size = 0.75; bl.color = (1.0, 0.97, 0.84)
    bl_o = bpy.data.objects.new("Backlight", bl); bpy.context.collection.objects.link(bl_o)
    bl_o.location = mathutils.Vector(c_pt - u_vec * 0.35 + out_dir * 0.25)
    bl_o.rotation_euler = (mathutils.Vector(c_pt) - bl_o.location).to_track_quat("-Z", "Y").to_euler()
    fv7.aim_camera(cam, loc=c_pt + u_vec * 0.22 - out_dir * 0.07, target=c_pt, lens=85.0, fstop=8.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_backlight.png"); bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(bl_o, do_unlink=True)

    # 4. Macro Edge-On
    sun.rotation_euler = (math.radians(58.0), math.radians(12.0), math.radians(-115.0)); sun.data.energy = 4.2
    fv7.aim_camera(cam, loc=c_pt + side_dir * 0.22 + u_vec * 0.085, target=c_pt - side_dir * 0.03, lens=85.0, fstop=8.0)
    bpy.context.scene.render.filepath = str(OUT_DIR / "macro_edge_on.png"); bpy.ops.render.render(write_still=True)

    print(f"Quixel benchmark rendered in {time.time() - t0:.1f}s -> {OUT_DIR}")


if __name__ == "__main__":
    main()
