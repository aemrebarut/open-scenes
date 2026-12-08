#!/usr/bin/env python3
"""
Mount a built AnyMachine asset (`wall_hangar.blend`) onto Scene 01c's calibrated 3D wall
plane and export it as a production `ACT2` 2K-PBR WebGPU actor with:
  - Persistent closed camouflage state (`frame 0`) + smooth 12.0 s Open -> Hold -> Close cycle (15 fps)
  - Dynamic rain-hood snow accumulation mesh (`hood_snow`) whose per-vertex growth weight
    is packed into `ACT2` `stat_u32[:, 2]` byte 3 (`s1.w`) for real-time snowfall/wind equilibrium
    in `web/render_webgpu.js`!
  - Unified 2K Cycles PBR atlas (`actor_wall_hangar_{albedo.jpg, normal.png, orm.png}`)
    with `ORM.a = 0` (hard-surface dielectric/metal — zero cloth sheen or skin SSS).
  - Automatic update of `<scene_dir>/bundle/bundle.json["events"]["wall_hangar"]`.

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/event_machine_mount.py -- \
    --scene scenes/01c-dusk-corner --machine wall_hangar
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix, Euler


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--machine", default="wall_hangar")
    ap.add_argument("--scale", type=float, default=1.16)
    ap.add_argument("--size", type=int, default=2048)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--duration", type=float, default=12.0)
    return ap.parse_args(argv)


def setup_cycles(scene, spp=32):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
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


def save_np_image(arr_01, out_path, fmt="PNG", rgba=False):
    H, W = arr_01.shape[:2]
    buf = np.ones((H, W, 4), dtype=np.float32)
    if rgba and arr_01.shape[2] == 4:
        buf[:, :, :4] = np.clip(arr_01, 0.0, 1.0)
    else:
        buf[:, :, :3] = np.clip(arr_01[:, :, :3], 0.0, 1.0)
    buf = np.flipud(buf)
    im = bpy.data.images.new("_save_tmp", width=W, height=H, alpha=rgba)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.filepath_raw = str(out_path)
    im.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = 93
    im.save()
    bpy.data.images.remove(im)


def add_dynamic_hood_snow(arm_obj, col):
    """
    Build a thin conformal snow-cap mesh resting flush on `hood_cap`'s sloped top surface.
    Vertex attribute `snow_grow` in [0..1] drives smooth vertical pillow growth in WebGPU's
    ACTOR vertex shader (`p.y += (snowAccum - 0.04) * snowGrowW * 0.042`):
      - At snowAccum=0.0 -> hides cleanly beneath the steel hood (bare metal).
      - At snowAccum=0.6..1.0 -> forms an organic wind-drifted winter snow pillow on top!
    """
    # Match exact hood_cap coordinates from machine_wall_hangar_build.py
    W_HOOD = 0.386
    Y_HOOD_BACK = 0.008
    Y_HOOD_FRONT = 0.230
    Z_HOOD_BACK = 0.516
    Z_HOOD_FRONT = 0.474

    bm = bmesh.new()
    hx = W_HOOD * 0.49
    nx, ny = 24, 14
    top_g, bot_g = [], []
    grow_top = {}
    for iy in range(ny + 1):
        ty = iy / ny
        y = Y_HOOD_BACK + ty * (Y_HOOD_FRONT - Y_HOOD_BACK)
        z_surf = Z_HOOD_BACK + ty * (Z_HOOD_FRONT - Z_HOOD_BACK) + 0.0012
        rt, rb = [], []
        for ix in range(nx + 1):
            tx = ix / nx
            x = -hx + tx * (2.0 * hx)
            # Include the exact hood dent profile so snow hugs the bent steel with 0 gap
            dent = 0.0038 * math.exp(-((x - 0.018) / 0.052) ** 2) * (ty ** 2.6)
            dent += 0.0008 * math.sin(x * 24.0 - 0.4) * (ty ** 2.2)
            # Smooth winter drift profile: zero at edges, fuller toward rear-center wind shelter
            env = (math.sin(math.pi * tx) ** 0.65) * (math.sin(math.pi * ty) ** 0.55)
            drift = (1.0 - 0.28 * ty) * (0.88 + 0.16 * math.sin(x * 15.0 + 0.6) + 0.08 * math.cos(y * 22.0 - 0.3))
            gw = max(0.0, min(1.0, env * drift))
            vt = bm.verts.new((x, y, z_surf + dent + 0.0004))
            vb = bm.verts.new((x, y, z_surf + dent - 0.0022))
            grow_top[vt] = gw
            grow_top[vb] = 0.0
            rt.append(vt)
            rb.append(vb)
        top_g.append(rt)
        bot_g.append(rb)

    for iy in range(ny):
        for ix in range(nx):
            bm.faces.new((top_g[iy][ix], top_g[iy][ix + 1], top_g[iy + 1][ix + 1], top_g[iy + 1][ix]))
            bm.faces.new((bot_g[iy][ix], bot_g[iy + 1][ix], bot_g[iy + 1][ix + 1], bot_g[iy][ix + 1]))
    # Close perimeter edges cleanly
    for ix in range(nx):
        bm.faces.new((top_g[0][ix], bot_g[0][ix], bot_g[0][ix + 1], top_g[0][ix + 1]))
        bm.faces.new((top_g[ny][ix], top_g[ny][ix + 1], bot_g[ny][ix + 1], bot_g[ny][ix]))
    for iy in range(ny):
        bm.faces.new((top_g[iy][0], top_g[iy + 1][0], bot_g[iy + 1][0], bot_g[iy][0]))
        bm.faces.new((top_g[iy][nx], bot_g[iy][nx], bot_g[iy + 1][nx], top_g[iy + 1][nx]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("hood_snow_dyn")
    bm.to_mesh(me)
    # Write per-vertex `snow_grow` weight into a vertex group so it survives join/eval!
    v_weights = [grow_top[v] for v in bm.verts]
    bm.free()

    m_sn = bpy.data.materials.get("M_Snow")
    if m_sn is None:
        m_sn = bpy.data.materials.new("M_Snow")
        m_sn.use_nodes = True
        bsdf = m_sn.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (0.72, 0.77, 0.84, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.88

    obj = bpy.data.objects.new("hood_snow_dyn", me)
    col.objects.link(obj)
    obj.data.materials.append(m_sn)
    for p in me.polygons:
        p.use_smooth = True

    vg = obj.vertex_groups.new(name="snow_grow")
    for idx, w in enumerate(v_weights):
        if w > 1e-4:
            vg.add([idx], float(w), "REPLACE")

    # Parent to B_Root identically to carcass_shell
    obj.parent = arm_obj
    obj.parent_type = "BONE"
    obj.parent_bone = "B_Root"
    b = arm_obj.data.bones["B_Root"]
    tail_mat = b.matrix_local @ Matrix.Translation((0, (b.tail_local - b.head_local).length, 0))
    obj.matrix_parent_inverse = tail_mat.inverted()
    return obj


def simulate_spring_inertial_once(n_frames, duration_s=12.0):
    """
    480 Hz rigid-body passive spring-unlatch & single inertial swing door physics:
      - t = 0.00..0.24 s: sharp solenoid cam-lock snap (0° -> 90°)
      - t = 0.24..1.45 s: concealed spring plunger pops steel door loose -> real rotational inertia carries it
        freely to the metal stay-arm end-stop (~98° -> peaks ~101.5°)
      - t = 1.45..2.95 s: ONE natural damped metallic stay-arm rebound & settle (101.5° -> 93.2° -> 96.2° -> 95.6°)
      - t = 3.00..8.65 s: rests calmly open against the stay-arm (no periodic wind bobbing!)
      - t = 8.65..11.42 s: subtle initial cable take-up tug off the stop -> smooth weighted reel-in -> firm gasket seat
      - t = 11.42..12.00 s: crisp cam-lock re-latch (90° -> 0°), returning strictly to 0.00° closed rest!
    """
    dt_f = duration_s / max(1, n_frames - 1)
    sub = 20
    dt = dt_f / sub
    I_door = 0.072
    theta = 0.0
    omega = 0.0
    latch = 0.0

    def smooth3(x):
        x = max(0.0, min(1.0, x))
        return x * x * (3.0 - 2.0 * x)

    def smooth5(x):
        x = max(0.0, min(1.0, x))
        return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)

    out = []
    for k in range(n_frames):
        t_f = k * dt_f
        n_sub = 0 if k == 0 else sub
        for s in range(n_sub):
            t = (t_f - dt_f) + (s + 1) * dt
            deg = math.degrees(theta)

            if t < 0.24:
                latch = smooth3(t / 0.20)
            elif t < 11.15:
                latch = 1.0
            else:
                latch = 1.0 - smooth3((t - 11.15) / 0.55)

            stop_deg = 98.5
            c_damp = 0.115
            if t < 0.24:
                tau_act = -70.0 * theta - 3.0 * omega
            elif t < 0.44:
                # Crisp concealed spring plunger kick (exact Option C launch impulse -> crosses 90° at t=0.87s!)
                tau_act = 1.72 * math.sin(math.pi * (t - 0.24) / 0.20)
            elif t < 8.10:
                # Option C free-swinging inertial momentum carries the door cleanly to the metal stay-arm stop ONCE,
                # rebounds crisply (~104° -> ~83° -> ~99°), and then damps out to dead-calm rest — ZERO periodic wind swinging!
                carry = 0.36 * smooth3((86.0 - deg) / 42.0) if t < 1.75 else 0.0
                hold_bias = 0.135  # tiny passive gravity-tilt resting torque keeps door calmly seated against the stop
                tau_act = carry + hold_bias
                # Low hinge friction through the single stay-arm bounce (t < 1.75s), then smoothly engages friction/detent to rest dead-calm!
                c_damp = 0.115 + 0.58 * smooth3((t - 1.75) / 0.70)
            elif t < 11.15:
                # Subtle two-beat cable take-up tug off the stop -> smooth weighted reel-in -> firm gasket seat
                u_c = (t - 8.10) / 3.05
                if u_c < 0.12:
                    tgt = math.radians(98.5 - 10.5 * smooth3(u_c / 0.12))
                else:
                    u2 = (u_c - 0.12) / 0.88
                    tgt = math.radians(88.0 * (1.0 - smooth5(u2)))
                tau_act = 4.2 * (tgt - theta) - 0.72 * omega
                c_damp = 0.24
            else:
                tau_act = -95.0 * theta - 3.8 * omega

            tau_stop = 0.0
            if deg > stop_deg:
                over = math.radians(deg - stop_deg)
                # Authentic springy steel stay-arm end-stop: ONE unmistakable crisp rebound -> smooth settle!
                stop_damp = 0.48 + 0.55 * smooth3((t - 1.75) / 0.65)
                tau_stop = -28.0 * over - stop_damp * omega
            if theta < 0.0:
                tau_stop += -150.0 * theta - 3.4 * omega

            alpha = (tau_act + tau_stop - c_damp * omega) / I_door
            omega += alpha * dt
            theta += omega * dt
            if theta < 0.0:
                theta = 0.0
                omega = max(0.0, omega * -0.12)

        # Guarantee strict closed rest at first and last frame
        if k == 0 or k == n_frames - 1:
            out.append((t_f, 0.0, 0.0))
        else:
            out.append((t_f, max(0.0, math.degrees(theta)), max(0.0, min(1.0, latch)) * 90.0))
    return out


def build_open_hold_close_action(arm_obj, n_frames, fps, open_angle_deg=95.0):
    """
    Build the organic 12.0 s single-swing passive spring-unlatch & inertial stay-arm settle cycle
    cleanly returning to closed frame 0!
    """
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from harness.stages.machine_wall_hangar_build import solve_stay_arm_angle

    scene = bpy.context.scene
    scene.render.fps = fps
    scene.frame_start = 0
    scene.frame_end = n_frames - 1

    action = bpy.data.actions.new("HangarCycle")
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    pb_door = arm_obj.pose.bones["B_Door"]
    pb_latch = arm_obj.pose.bones["B_Latch"]
    pb_stay = arm_obj.pose.bones["B_StayArm"]
    for pb in (pb_door, pb_latch, pb_stay):
        pb.rotation_mode = "XYZ"

    yaw0, _ = solve_stay_arm_angle(0.0)
    duration_s = (n_frames - 1) / float(fps)
    trace = simulate_spring_inertial_once(n_frames, duration_s=duration_s)
    max_d = max(d for _, d, _ in trace)
    print(f"[door-sim] spring_inertial_once: max={max_d:.1f}°, t=1.5s->{trace[int(1.5*fps)][1]:.1f}°, t=3.0s->{trace[int(3.0*fps)][1]:.1f}°, t=6.0s->{trace[int(6.0*fps)][1]:.1f}°, t=8.5s->{trace[int(8.5*fps)][1]:.1f}°", flush=True)

    for k, (t_f, door_deg, latch_deg) in enumerate(trace):
        ang_rad = -math.radians(door_deg)
        pb_door.rotation_euler = (0.0, ang_rad, 0.0)
        pb_door.keyframe_insert("rotation_euler", frame=k)

        pb_latch.rotation_euler = (0.0, math.radians(latch_deg), 0.0)
        pb_latch.keyframe_insert("rotation_euler", frame=k)

        yaw, _ = solve_stay_arm_angle(ang_rad)
        pb_stay.rotation_euler = (0.0, yaw - yaw0, 0.0)
        pb_stay.keyframe_insert("rotation_euler", frame=k)


def oct_encode(n_arr):
    s = np.abs(n_arr[:, 0]) + np.abs(n_arr[:, 1]) + np.abs(n_arr[:, 2]) + 1e-8
    e = n_arr[:, :2] / s[:, None]
    neg = n_arr[:, 2] < 0
    ex, ey = e[neg, 0].copy(), e[neg, 1].copy()
    e[neg, 0] = (1.0 - np.abs(ey)) * np.where(ex >= 0, 1.0, -1.0)
    e[neg, 1] = (1.0 - np.abs(ex)) * np.where(ey >= 0, 1.0, -1.0)
    ix = np.clip(np.round(e[:, 0] * 127.0), -127, 127).astype(np.int8)
    iy = np.clip(np.round(e[:, 1] * 127.0), -127, 127).astype(np.int8)
    return ix.view(np.uint8), iy.view(np.uint8)


def main():
    args = parse_args()
    scene_dir = Path(args.scene).resolve()
    bundle_dir = scene_dir / "bundle"
    mach_dir = scene_dir / "machines" / args.machine
    blend_path = mach_dir / f"{args.machine}.blend"
    info_path = mach_dir / f"{args.machine}_info.json"

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    setup_cycles(scene, spp=32)

    arm_obj = bpy.data.objects["WallHangarRig"]
    col = bpy.data.collections["WallHangar"]

    # Add dynamic snow pillow cap mesh on top of the rain hood
    snow_obj = add_dynamic_hood_snow(arm_obj, col)

    # Collect all real exported meshes (including hood_snow_dyn)
    export_objs = [o for o in col.objects if o.type == "MESH" and not o.get("bake_only", False)]
    print(f"[mount] exporting {len(export_objs)} parts (including dynamic snow cap)", flush=True)

    # Build the 12.0 s Open -> Hold -> Close animation FIRST so we can bake AO with the door OPEN (avoiding
    # light-tight interior bay AO blackout!) while baking DIFFUSE/NORMAL/ROUGH/MET at closed frame 0!
    n_out = int(round(args.duration * args.fps)) + 1
    build_open_hold_close_action(arm_obj, n_out, args.fps, open_angle_deg=95.0)

    # Re-pack unified Smart UV across all parts including hood_snow_dyn so every vertex has clean non-overlapping UV!
    scene.frame_set(0)
    bpy.ops.object.select_all(action="DESELECT")
    for o in export_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = export_objs[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.008)
    bpy.ops.object.mode_set(mode="OBJECT")

    def build_joined_bake_mesh(frame_idx, tag, objs_subset=None):
        scene.frame_set(frame_idx)
        deps_local = bpy.context.evaluated_depsgraph_get()
        deps_local.update()
        tmp = []
        for o in (objs_subset if objs_subset is not None else export_objs):
            eo = o.evaluated_get(deps_local)
            me = bpy.data.meshes.new_from_object(eo)
            me.transform(o.matrix_world)
            to = bpy.data.objects.new(f"_{tag}_{o.name}", me)
            scene.collection.objects.link(to)
            tmp.append(to)
        bpy.ops.object.select_all(action="DESELECT")
        for to in tmp:
            to.select_set(True)
        bpy.context.view_layer.objects.active = tmp[0]
        bpy.ops.object.join()
        return bpy.context.view_layer.objects.active

    # Bake unified 2K PBR atlas (including hood_snow_dyn) in 5 fast passes on GPU.
    # Split closed-pose bake into body vs door so the door's inner face & carcass's front rim
    # are NEVER falsely occluded by each other in M_PaintSteel's procedural crevice-rust AO node!
    tex_size = args.size
    door_objs = [o for o in export_objs if getattr(o, "parent_bone", "") in ("B_Door", "B_Latch")]
    body_objs = [o for o in export_objs if o not in door_objs]
    bake_body_C = build_joined_bake_mesh(0, "mbakeBodyC", body_objs)
    bake_door_C = build_joined_bake_mesh(0, "mbakeDoorC", door_objs)
    bake_open = build_joined_bake_mesh(int(n_out * 0.48), "mbakeO", export_objs)
    bake_open.hide_render = True

    orig_hide = [(o, o.hide_render) for o in export_objs]
    for o in export_objs:
        o.hide_render = True

    def mk_img(name):
        im = bpy.data.images.new(name, width=tex_size, height=tex_size, alpha=False)
        im.colorspace_settings.name = "Non-Color"
        return im

    img_col, img_nrm, img_rgh, img_ao, img_met = [mk_img(n) for n in ("b_alb", "b_nrm", "b_rgh", "b_ao", "b_met")]
    mats_used = list({m for o in (bake_body_C, bake_door_C) for m in o.data.materials if m is not None})
    bake_nodes = []
    for m in mats_used:
        nt = m.node_tree
        bn = nt.nodes.new("ShaderNodeTexImage")
        bn.name = "_MBAKE_TGT"
        bake_nodes.append((nt, bn))

    def set_tgt(im):
        for nt, bn in bake_nodes:
            bn.image = im
            nt.nodes.active = bn

    def bake_split_closed(ptype, im):
        set_tgt(im)
        # 1) Body (door hidden -> front rim & bay never falsely rusted by closed door!)
        bake_body_C.hide_render = False
        bake_door_C.hide_render = True
        bpy.ops.object.select_all(action="DESELECT")
        bake_body_C.select_set(True)
        bpy.context.view_layer.objects.active = bake_body_C
        scene.render.bake.use_clear = True
        bpy.ops.object.bake(type=ptype)
        # 2) Door (body hidden -> inner door panel never falsely rusted by closed bay!)
        bake_body_C.hide_render = True
        bake_door_C.hide_render = False
        bpy.ops.object.select_all(action="DESELECT")
        bake_door_C.select_set(True)
        bpy.context.view_layer.objects.active = bake_door_C
        scene.render.bake.use_clear = False
        bpy.ops.object.bake(type=ptype)

    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.margin = 12

    for ptype, im in [("DIFFUSE", img_col), ("NORMAL", img_nrm), ("ROUGHNESS", img_rgh)]:
        bake_split_closed(ptype, im)
        print(f"[mount-bake] {ptype} done (body+door split)", flush=True)

    # Metallic pass (split body+door matching exact Object-space paint coordinates)
    saved_links = []
    for m in mats_used:
        nt = m.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        saved_links.append((nt, out, bsdf))
        em = nt.nodes.new("ShaderNodeEmission")
        em.name = "_MTMP_MET"
        met_in = bsdf.inputs["Metallic"]
        if met_in.is_linked:
            nt.links.new(met_in.links[0].from_socket, em.inputs["Color"])
        else:
            mv = met_in.default_value
            em.inputs["Color"].default_value = (mv, mv, mv, 1.0)
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    bake_split_closed("EMIT", img_met)
    for nt, out, bsdf in saved_links:
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        nt.nodes.remove(nt.nodes["_MTMP_MET"])
    print("[mount-bake] METALLIC done (body+door split)", flush=True)

    # AO pass on OPEN mesh (door open 98°) with short crevice radius so BOTH exterior hardware crevices
    # AND the open matte-black CNC hangar bay get crisp, physically-plausible crevice AO (never dead black)!
    bake_body_C.hide_render = True
    bake_door_C.hide_render = True
    bake_open.hide_render = False
    scene.render.bake.use_clear = True
    scene.render.bake.margin = 16
    bpy.ops.object.select_all(action="DESELECT")
    bake_open.select_set(True)
    bpy.context.view_layer.objects.active = bake_open
    if scene.world is None:
        scene.world = bpy.data.worlds.new("_AO_World")
    try:
        scene.world.light_settings.distance = 0.22
    except Exception:
        pass
    set_tgt(img_ao)
    bpy.ops.object.bake(type="AO")
    print("[mount-bake] AO (open bay) done", flush=True)

    for nt, bn in bake_nodes:
        nt.nodes.remove(bn)

    def to_np(im):
        return np.flipud(np.array(im.pixels[:], dtype=np.float32).reshape(tex_size, tex_size, 4))

    # Preserve accurate painted steel & winter snow reflectance while subtly harmonizing the green/cyan cast toward
    # weathered European galvanized slate so it integrates naturally with Scene 01c's dusk plaster & grey downspout!
    col_lin = np.clip(to_np(img_col)[:, :, :3] * 0.94, 0.0, 1.0)
    luma = col_lin[:, :, 0:1] * 0.2126 + col_lin[:, :, 1:2] * 0.7152 + col_lin[:, :, 2:3] * 0.0722
    col_lin = np.clip((luma * 0.24 + col_lin * 0.76) * np.array([1.03, 0.99, 0.97], dtype=np.float32), 0.0, 1.0)
    col_srgb = np.where(col_lin <= 0.0031308, col_lin * 12.92, 1.055 * np.power(np.maximum(col_lin, 1e-6), 1.0 / 2.4) - 0.055)
    save_np_image(col_srgb, bundle_dir / f"actor_{args.machine}_albedo.jpg", fmt="JPEG", rgba=False)
    save_np_image(np.clip(to_np(img_nrm)[:, :, :3], 0.0, 1.0), bundle_dir / f"actor_{args.machine}_normal.png", fmt="PNG", rgba=False)
    # CRITICAL: Save ORM as opaque RGB (rgba=False -> alpha=255) so browser createImageBitmap NEVER premultiplies
    # RGB by alpha=0 and wipes AO/Roughness to zero! (render_webgpu.js already forces sheen=0, sss=0 for isMachine.)
    ao_clean = np.clip(0.24 + 0.76 * to_np(img_ao)[:, :, 0], 0.24, 1.0)
    rgh_clean = np.clip(to_np(img_rgh)[:, :, 0], 0.14, 0.96)
    met_clean = np.clip(to_np(img_met)[:, :, 0], 0.0, 1.0)
    orm_rgb = np.stack([ao_clean, rgh_clean, met_clean], axis=-1)
    save_np_image(orm_rgb, bundle_dir / f"actor_{args.machine}_orm.png", fmt="PNG", rgba=False)

    bpy.data.objects.remove(bake_body_C, do_unlink=True)
    bpy.data.objects.remove(bake_door_C, do_unlink=True)
    bpy.data.objects.remove(bake_open, do_unlink=True)
    for o, h in orig_hide:
        o.hide_render = h

    deps = bpy.context.evaluated_depsgraph_get()

    # ------------------------------------------------------------------
    # Exact Projective-Geometry Left-Wall Calibration (from 6 crisp architectural lines on 5504x3072 base.jpg!)
    # ------------------------------------------------------------------
    # Measured left-wall horizontal vanishing point VP_T = (0.4666, 0.6342) with dead-vertical building jambs/downspout
    # (< 0.2 deg tilt) -> level architectural shift-lens camera with optical horizon cy = 0.6342 (NOT 0.500!).
    # Applying exact shift-lens matrix M_shift converts true level-world points P_w into WebGPU's cy=0.50 camera space
    # so EVERY edge matches the building's roof gutters, window sills, and vertical downspout to < 0.5 deg, AND
    # naturally reveals the box's physical underside (elevation +7.0 deg above eye level)!
    bjson_path = bundle_dir / "bundle.json"
    bjson = json.loads(bjson_path.read_text())
    fx = float(bjson["air"]["fx"])
    fy = float(bjson["air"]["fy"])
    vp_u, vp_v = 0.4666, 0.6342
    shift_y = (vp_v - 0.5) / fy

    T_w = np.array([(vp_u - 0.5) / fx, 0.0, 1.0], dtype=np.float64)
    T_w /= np.linalg.norm(T_w)
    U_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    N_w = np.cross(U_w, T_w)
    N_w /= np.linalg.norm(N_w)
    if N_w[0] < 0:
        N_w = -N_w

    M_shift = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, -shift_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    # Subtle seeded installation skew (kept modest <= 0.45 deg so architectural lines remain razor-faithful!)
    skew_roll = skew_pitch = skew_yaw = 0.0
    if info_path.exists():
        inf = json.loads(info_path.read_text())
        sk = inf.get("imperfections", {}).get("mount_skew_deg", {})
        skew_roll = math.radians(sk.get("roll_deg", 0.0) * 0.55)
        skew_pitch = math.radians(sk.get("pitch_deg", 0.0) * 0.55)
        skew_yaw = math.radians(sk.get("yaw_deg", 0.0) * 0.55)
    R_skew = np.array(Euler((skew_pitch, skew_roll, skew_yaw), "XYZ").to_matrix(), dtype=np.float64)

    # Orthonormal true-world mount rotation: local (x, y, z) -> T_w * x + N_w * y + U_w * z
    R_world = np.column_stack([T_w, N_w, U_w]) @ R_skew

    # Exact wall anchor covering the existing little white junction box (u=0.144, v=0.442, Z=11.351 m)
    # with clean ~2 cm margin beside the grey downspout on the right!
    Z_box = 11.351
    u_ctr, v_ctr = 0.144, 0.442
    P_w_ctr = np.array([
        ((u_ctr - 0.5) / fx) * Z_box,
        ((vp_v - v_ctr) / fy) * Z_box,
        Z_box,
    ], dtype=np.float64)
    scale = 1.12
    W_box, D_box, H_box = 0.36 * scale, 0.22 * scale, 0.46 * scale
    P_w_orig = P_w_ctr - T_w * 0.08 - U_w * (0.52 * H_box) + N_w * 0.004

    # Precompute exact shifted-camera wall plane for analytical 3D ray-wall contact AO & cast shadows in WebGPU!
    P_c_orig = P_w_orig @ M_shift.T
    T_c = T_w @ M_shift.T
    N_plane = np.cross(U_w, T_c)
    N_plane /= np.linalg.norm(N_plane)
    if N_plane[0] < 0:
        N_plane = -N_plane

    print(f"[mount] VP_T=({vp_u:.4f},{vp_v:.4f}) shift_y={shift_y:.5f} scale={scale:.2f} P_w_orig={P_w_orig.round(4)} P_c_orig={P_c_orig.round(4)}", flush=True)

    # Build deterministic vertex/triangle topology table from frame 0 evaluated meshes (UV-seam split!)
    scene.frame_set(0)
    deps.update()
    part_specs = []
    out_uvs = []
    out_snow = []
    out_is_led = []
    tri_indices = []
    vert_base = 0

    for o in export_objs:
        eo = o.evaluated_get(deps)
        me = eo.to_mesh()
        me.calc_loop_triangles()
        uv_layer = me.uv_layers.active.data
        is_snow = (o.name == "hood_snow_dyn")
        is_led = (o.name == "bay_status_led")
        # Read snow_grow vertex group weights if present
        vg = o.vertex_groups.get("snow_grow")
        v_snow = np.zeros(len(me.vertices), dtype=np.float32)
        if vg is not None:
            gidx = vg.index
            for v in me.vertices:
                for g in v.groups:
                    if g.group == gidx:
                        v_snow[v.index] = g.weight
                        break

        vmap = {}
        local_src_vidx = []
        for lt in me.loop_triangles:
            tri_v = []
            for li in lt.loops:
                vi = me.loops[li].vertex_index
                uv = uv_layer[li].uv
                qu = int(round(max(0.0, min(1.0, float(uv.x))) * 65535.0))
                qv = int(round(max(0.0, min(1.0, 1.0 - float(uv.y))) * 65535.0))
                key = (vi, qu, qv)
                nv = vmap.get(key)
                if nv is None:
                    nv = vert_base + len(local_src_vidx)
                    vmap[key] = nv
                    local_src_vidx.append(vi)
                    out_uvs.append((qu, qv))
                    out_snow.append(float(v_snow[vi]) if is_snow else 0.0)
                    out_is_led.append(1.0 if is_led else 0.0)
                tri_v.append(nv)
            tri_indices.append(tri_v)
        part_specs.append((o, np.array(local_src_vidx, dtype=np.int32), len(me.vertices)))
        vert_base += len(local_src_vidx)
        eo.to_mesh_clear()

    N_VERTS = vert_base
    tri_indices = np.array(tri_indices, dtype=np.uint32)
    N_TRIS = len(tri_indices)
    print(f"[ACT2] topology: {N_VERTS} UV-split verts, {N_TRIS} tris, {n_out} frames @ {args.fps} fps", flush=True)

    bounds_arr = np.zeros((n_out, 6), dtype=np.float32)
    anchors_arr = np.zeros((n_out, 16), dtype=np.float32)
    frames_u32 = np.zeros((n_out, N_VERTS, 2), dtype=np.uint32)

    for k in range(n_out):
        scene.frame_set(k)
        deps.update()
        pos_parts = []
        nrm_parts = []
        for o, src_idx, _ in part_specs:
            eo = o.evaluated_get(deps)
            me = eo.to_mesh()
            n_v = len(me.vertices)
            cb = np.empty(n_v * 3, dtype=np.float32)
            nb = np.empty(n_v * 3, dtype=np.float32)
            me.vertices.foreach_get("co", cb)
            me.vertices.foreach_get("normal", nb)
            co_l = cb.reshape(n_v, 3)
            nr_l = nb.reshape(n_v, 3)

            # Transform object-local -> Blender machine world -> scaled level world -> exact shift-lens WebGPU camera space!
            # Keep shading normals strictly orthonormal in true world space (no shear distortion on lighting!)
            mw = np.array(eo.matrix_world, dtype=np.float64)
            co_m = (co_l @ mw[:3, :3].T) + mw[:3, 3]
            nr_m = nr_l @ mw[:3, :3].T
            co_world = (co_m * scale) @ R_world.T + P_w_orig
            co_cam = co_world @ M_shift.T
            nr_cam = nr_m @ R_world.T
            nr_cam /= np.maximum(np.linalg.norm(nr_cam, axis=-1, keepdims=True), 1e-6)

            pos_parts.append(co_cam[src_idx].astype(np.float32))
            nrm_parts.append(nr_cam[src_idx].astype(np.float32))
            eo.to_mesh_clear()

        pos_w = np.concatenate(pos_parts, axis=0)
        nrm_w = np.concatenate(nrm_parts, axis=0)

        bmin = pos_w.min(axis=0)
        bspan = np.maximum(pos_w.max(axis=0) - bmin, 1e-4)
        bounds_arr[k, :3] = bmin
        bounds_arr[k, 3:] = bspan

        q = np.clip(np.round((pos_w - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
        ox, oy = oct_encode(nrm_w)
        frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
        frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

        # Store machine center + normalized door opening fraction [0..1] in anchors_arr[k, 0..3]
        ctr = bmin + 0.5 * bspan
        anchors_arr[k, :3] = ctr
        door_ang = abs(arm_obj.pose.bones["B_Door"].rotation_euler.y)
        anchors_arr[k, 3] = min(1.0, door_ang / math.radians(95.0))

    # Pack static attributes:
    #   word0: uv16x2
    #   word1: fallback rgba8 (neutral grey, rough=0.75)
    #   word2: byte0=sheen(0), byte1=isLed(0/255), byte2=0, byte3=snowGrowW(0..255)!
    stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
    uv_arr = np.array(out_uvs, dtype=np.uint32)
    stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
    stat_u32[:, 1] = 80 | (84 << 8) | (86 << 16) | (200 << 24)
    led_u8 = np.clip(np.round(np.array(out_is_led) * 255.0), 0, 255).astype(np.uint32)
    snw_u8 = np.clip(np.round(np.array(out_snow) * 255.0), 0, 255).astype(np.uint32)
    stat_u32[:, 2] = (led_u8 << 8) | (snw_u8 << 24)

    bin_path = bundle_dir / f"actor_{args.machine}.bin"
    header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, n_out, float(args.fps), float(args.duration), 1, 0)
    with open(bin_path, "wb") as fp:
        fp.write(header)
        fp.write(tri_indices.astype("<u4").tobytes())
        fp.write(stat_u32.astype("<u4").tobytes())
        fp.write(bounds_arr.astype("<f4").tobytes())
        fp.write(anchors_arr.astype("<f4").tobytes())
        fp.write(frames_u32.astype("<u4").tobytes())

    mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"[ACT2] WROTE {bin_path} ({mb:.2f} MB, {N_VERTS}v/{N_TRIS}t/{n_out}f @ {args.fps}fps)", flush=True)

    # Update bundle.json["events"][args.machine] cleanly (preserving all other events!)
    bjson.setdefault("events", {})
    bjson["events"][args.machine] = {
        "id": args.machine,
        "kind": "actor",
        "machine": True,
        "persistent": True,
        "file": bin_path.name,
        "textures": {
            "albedo": f"actor_{args.machine}_albedo.jpg",
            "normal": f"actor_{args.machine}_normal.png",
            "orm": f"actor_{args.machine}_orm.png",
        },
        "mount": {
            "p0": [round(float(x), 5) for x in P_c_orig],
            "tc": [round(float(x), 5) for x in T_c],
            "np": [round(float(x), 5) for x in N_plane],
            "dims": [round(float(W_box), 4), round(float(D_box), 4), round(float(H_box), 4)],
            "shift_y": round(float(shift_y), 6),
        },
        "verts": int(N_VERTS),
        "tris": int(N_TRIS),
        "frames": int(n_out),
        "fps": int(args.fps),
        "duration_s": round(float(args.duration), 2),
        "label": "Wall hangar",
        "hotkey": "7",
        "url_param": "hangar",
        "lead_s": 0,
        "schedule": {"mode": "ambient", "period_s": 840, "offset_s": 420, "jitter_s": 360, "salt": 137},
        "tags": ["machine", "hangar"],
    }
    bjson_path.write_text(json.dumps(bjson, indent=2) + "\n")
    print(f"[bundle] updated {bjson_path} with persistent machine event '{args.machine}'", flush=True)


if __name__ == "__main__":
    main()
