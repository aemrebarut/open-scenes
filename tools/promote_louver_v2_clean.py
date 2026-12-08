#!/usr/bin/env python3
"""
Promote Fable's `v2_clean` open-bore ducted lift-fan nose design into the
production `louver_interceptor` asset (`louver_interceptor.blend`, `.glb`, `_info.json`),
rigged with B_Root, B_Optic, B_Wing_L, B_Wing_R, and spinning B_FrontFan.

Run via Blender 5.2+:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
    --python tools/promote_louver_v2_clean.py -- \
    --out scenes/01c-dusk-corner/machines/louver_interceptor
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "harness" / "stages"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import machine_louver_interceptor_build as LI
import study_louver_interceptor_front_rotor as ST


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "scenes/01c-dusk-corner/machines/louver_interceptor"))
    return ap.parse_args(argv)


def main():
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build v2_clean directly via Fable's verified geometry builder
    v = ST.build_machine("v2_clean")
    col = v["col"]
    col.name = "LouverInterceptor"

    # Separate obsidian optic from static base so B_Optic tracks cleanly
    optic_obj = next(o for o in v["base"] if o.name == "nose_optic")
    root_objs = [o for o in v["base"] if o is not optic_obj] + list(v["static"]) + list(v["joints"])
    fan_objs = list(v["movers"]["fan"])
    wing_l_objs = list(v["wings"][-1])
    wing_r_objs = list(v["wings"][+1])

    # Keep fan in its exact mounted rest pose (M_fan) before parenting to B_FrontFan!
    v["pose_all"](0.0, 0.0)

    # 2. Build production armature (B_Root, B_Optic, B_Wing_L, B_Wing_R + spinning B_FrontFan!)
    arm_data = bpy.data.armatures.new("LouverInterceptorArm")
    arm_obj = bpy.data.objects.new("LouverInterceptorRig", arm_data)
    col.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    b_root = eb.new("B_Root")
    b_root.head = Vector((0.0, 0.110, 0.0))
    b_root.tail = Vector((0.0, 0.180, 0.0))

    b_opt = eb.new("B_Optic")
    b_opt.parent = b_root
    b_opt.head = Vector((0.0, 0.3436, 0.0))
    b_opt.tail = Vector((0.0, 0.3636, 0.0))

    # Front ducted lift fan axis: centered at (0, 0.256, 0.003), bone +Y pointing straight up (+Z)
    b_fan = eb.new("B_FrontFan")
    b_fan.parent = b_root
    b_fan.head = Vector((0.0, 0.256, 0.003))
    b_fan.tail = Vector((0.0, 0.256, 0.028))

    angles = {}
    for side, tag in ((-1, "L"), (+1, "R")):
        p = LI.hinge_pivot(side)
        ax, dep_rad = LI.solve_single_axis_kinematics(side)
        angles[tag] = dep_rad
        bw = eb.new(f"B_Wing_{tag}")
        bw.parent = b_root
        bw.head = p
        bw.tail = p + ax * 0.055

    bpy.ops.object.mode_set(mode="OBJECT")

    parts_by_bone = {
        "B_Root": root_objs,
        "B_Optic": [optic_obj],
        "B_FrontFan": fan_objs,
        "B_Wing_L": wing_l_objs,
        "B_Wing_R": wing_r_objs,
    }

    for bname, objs in parts_by_bone.items():
        b = arm_data.bones[bname]
        tail_mat = b.matrix_local @ Matrix.Translation((0.0, (b.tail_local - b.head_local).length, 0.0))
        inv_mat = tail_mat.inverted()
        for o in objs:
            mw = o.matrix_world.copy()
            o.parent = arm_obj
            o.parent_type = "BONE"
            o.parent_bone = bname
            o.matrix_parent_inverse = inv_mat
            o.matrix_world = mw

    # 3. Create 60-frame DeployAndHover animation & run strict cross-bone clash check!
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 60
    act = bpy.data.actions.new("DeployAndHover")
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = act

    pb_wl = arm_obj.pose.bones["B_Wing_L"]
    pb_wr = arm_obj.pose.bones["B_Wing_R"]
    pb_op = arm_obj.pose.bones["B_Optic"]
    pb_fn = arm_obj.pose.bones["B_FrontFan"]
    for pb in (pb_wl, pb_wr, pb_op, pb_fn):
        pb.rotation_mode = "XYZ"

    def smooth5(x):
        x = max(0.0, min(1.0, x))
        return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)

    for f in range(1, 61):
        u = 0.0 if f <= 8 else (smooth5((f - 8) / 34.0) if f <= 42 else 1.0)
        pb_wl.rotation_euler = (0.0, angles["L"] * u, 0.0)
        pb_wr.rotation_euler = (0.0, angles["R"] * u, 0.0)
        pb_wl.keyframe_insert("rotation_euler", frame=f)
        pb_wr.keyframe_insert("rotation_euler", frame=f)
        hov = smooth5((f - 42) / 6.0) if f > 42 else 0.0
        pb_op.rotation_euler = (0.0, 0.0, math.radians(5.0) * math.sin((f - 42) * 0.35) * hov)
        pb_op.keyframe_insert("rotation_euler", frame=f)
        pb_fn.rotation_euler = (0.0, (f - 1) * 0.65 * (0.2 + 0.8 * u), 0.0)
        pb_fn.keyframe_insert("rotation_euler", frame=f)

    # Check clashes across wing deployment (excluding B_Optic vs B_Root flush socket if seated)
    clashes = LI.run_strict_clash_check(arm_obj, {
        "B_Root": root_objs,
        "B_FrontFan": fan_objs,
        "B_Wing_L": wing_l_objs,
        "B_Wing_R": wing_r_objs,
    }, n_frames=60)
    print(f"[promote-v2_clean] 60-frame cross-bone clashes: {len(clashes)}", flush=True)
    if clashes:
        for c in clashes[:10]:
            print("  CLASH:", c, flush=True)

    # Compute mesh stats & stowed bbox
    scene.frame_set(1)
    bpy.context.view_layer.update()
    all_meshes = [o for o in col.all_objects if o.type == "MESH"]
    n_verts = sum(len(o.data.vertices) for o in all_meshes)
    n_polys = sum(len(o.data.polygons) for o in all_meshes)
    mn, mx = ST.bbox(all_meshes)
    stowed_dims = [round(mx[i] - mn[i], 4) for i in range(3)]
    print(f"[promote-v2_clean] parts={len(all_meshes)} verts={n_verts} polys={n_polys} stowed_m={stowed_dims}", flush=True)

    # 4. Save production .blend, .glb & _info.json
    blend_path = out_dir / "louver_interceptor.blend"
    glb_path = out_dir / "louver_interceptor.glb"
    info_path = out_dir / "louver_interceptor_info.json"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    bpy.ops.export_scene.gltf(
        filepath=str(glb_path),
        export_format="GLB",
        export_animations=True,
        export_apply=False,
    )
    info = {
        "variant": "v2_clean",
        "title": "V2 clean Open-bore ducted lift fan",
        "parts": len(all_meshes),
        "verts": n_verts,
        "polys": n_polys,
        "stowed_dims_m": stowed_dims,
        "clashes_60f": len(clashes),
        "bones": list(parts_by_bone.keys()),
    }
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"[promote-v2_clean] WROTE {blend_path.name}, {glb_path.name}, {info_path.name}", flush=True)


if __name__ == "__main__":
    main()
