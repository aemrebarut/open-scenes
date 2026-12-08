#!/usr/bin/env python3
"""Ultra-Fast Blender 4.2 Cycles OptiX Persistent-Data Renderer for NVIDIA Warp Wet-Cloth Washers (`render_washers_warp.py`).

Reads the RTX 4090 NVIDIA Warp stitched-garment vertex cache (`proxy/washers_warp_cache.npz` + `washers_warp_meta.json`),
builds high-res 3D wet denim/flannel/terrycloth/cotton garment meshes inside calibrated stainless-steel drums (`W2`, `W3`),
and renders all 3 tracks (144 frames each @ 12 fps) with `use_persistent_data = True` so OptiX & OIDN stay hot in VRAM
(~0.25 s/frame!).

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/render_washers_warp.py -- --scene scenes/02a-night-laundry
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector, Matrix
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--spec", default="scenes/02a-night-laundry/proxy/washers_3d_spec.json")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--tile-w", type=int, default=72)
    ap.add_argument("--tile-h", type=int, default=120)
    ap.add_argument("--cols", type=int, default=30)
    ap.add_argument("--only-pass", type=int, default=0, help="0=both, 1=Pass1(tracks 0,1) only, 2=Pass2(track 2) only")
    ap.add_argument("--gpu-index", type=int, default=0)
    return ap.parse_args(argv)


def cam_to_bl(v):
    return Vector((float(v[0]), float(v[1]), -float(v[2])))


def setup_cycles(samples: int, gpu_index: int = 0):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    optix_devs = [d for d in prefs.devices if d.type == "OPTIX"]
    for i, d in enumerate(prefs.devices):
        d.use = (d.type == "OPTIX") and (optix_devs.index(d) == gpu_index if d in optix_devs else False)
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 1
    sc.cycles.transparent_max_bounces = 1
    sc.render.use_persistent_data = True
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "16"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("LaundromatWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.042, 0.030, 0.016, 1.0)
    bg.inputs["Strength"].default_value = 0.50


def make_stainless_drum_mat(name="StainlessDrum"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.90
    bsdf.inputs["Roughness"].default_value = 0.28

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (18.0, 18.0, 18.0)

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 3.2
    vor.inputs["Randomness"].default_value = 0.08

    ramp_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.16
    ramp_col.color_ramp.elements[0].color = (0.030, 0.030, 0.034, 1.0)
    ramp_col.color_ramp.elements[1].position = 0.24
    ramp_col.color_ramp.elements[1].color = (0.42, 0.40, 0.37, 1.0)

    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.16
    ramp_r.color_ramp.elements[0].color = (0.85, 0.85, 0.85, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.24
    ramp_r.color_ramp.elements[1].color = (0.26, 0.26, 0.26, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], ramp_col.inputs["Fac"])
    nt.links.new(vor.outputs["Distance"], ramp_r.inputs["Fac"])
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(ramp_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_rubber_mat():
    mat = bpy.data.materials.new("RubberGasket")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.038, 0.036, 0.035, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    return mat


def make_fabric_mat(name, base_rgb, wet=0.55, terry=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    # Wet fabrics darken realistically by 35-42% with fine woven micro-bump & damp specular clearcoat
    dark_mul = 1.0 - 0.38 * wet
    bsdf.inputs["Base Color"].default_value = (base_rgb[0] * dark_mul, base_rgb[1] * dark_mul, base_rgb[2] * dark_mul, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.82 - 0.24 * wet
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.24 * wet
        bsdf.inputs["Coat Roughness"].default_value = 0.28
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.42 if terry else 0.20
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 42.0 if terry else 24.0
    n1.inputs["Detail"].default_value = 7.0
    n1.inputs["Roughness"].default_value = 0.68
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.60 if terry else 0.42
    bump.inputs["Distance"].default_value = 0.006
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_drum_and_garments(w_id, basis_mat, pos0, faces_all, g_metas):
    root = bpy.data.objects.new(f"Washer_{w_id}_Root", None)
    bpy.context.collection.objects.link(root)
    root.matrix_world = basis_mat

    mat_steel = make_stainless_drum_mat(f"Steel_{w_id}")
    mat_rubber = make_rubber_mat()

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.215, depth=0.09, end_fill_type="NOTHING", location=(0, 0, 0))
    boot = bpy.context.active_object
    boot.name = f"W{w_id}_Boot"
    boot.parent = root
    boot.location = (0.0, 0.0, -0.045)
    boot.data.materials.append(mat_rubber)
    for p in boot.data.polygons:
        p.use_smooth = True

    drum_piv = bpy.data.objects.new(f"W{w_id}_DrumPivot", None)
    bpy.context.collection.objects.link(drum_piv)
    drum_piv.parent = root
    drum_piv.location = (0.0, 0.0, -0.25)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.242, depth=0.40, end_fill_type="NGON", location=(0, 0, 0))
    drum = bpy.context.active_object
    drum.name = f"W{w_id}_Drum"
    drum.parent = drum_piv
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for poly in drum.data.polygons:
        if poly.center.z > 0.15:
            poly.select = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="FACE")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    bpy.ops.object.mode_set(mode="OBJECT")
    for p in drum.data.polygons:
        p.use_smooth = True
    drum.data.materials.append(mat_steel)

    for bi in range(3):
        ang = bi * (2.0 * math.pi / 3.0) + 0.55
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        baf = bpy.context.active_object
        baf.name = f"W{w_id}_Baffle_{bi}"
        baf.parent = drum_piv
        baf.scale = (0.044, 0.042, 0.36)
        r_b = 0.214
        baf.location = (r_b * math.cos(ang), r_b * math.sin(ang), 0.0)
        baf.rotation_euler = (0.0, 0.0, ang)
        baf.data.materials.append(mat_steel)

    # Create ONE high-res Blender mesh per stitched garment (with Solidify thickness -> real folded wet clothes!)
    g_objs = []
    for gm in g_metas:
        v0, nv = int(gm["v0"]), int(gm["nv"])
        v1 = v0 + nv
        # Extract faces belonging to this garment
        f_mask = (faces_all[:, 0] >= v0) & (faces_all[:, 0] < v1)
        f_loc = (faces_all[f_mask] - v0).tolist()
        pts = pos0[v0:v1].astype(np.float32)

        mesh = bpy.data.meshes.new(f"W{w_id}_{gm['name']}_Mesh")
        mesh.from_pydata([tuple(p) for p in pts], [], f_loc)
        mesh.update()
        for p in mesh.polygons:
            p.use_smooth = True

        obj = bpy.data.objects.new(f"W{w_id}_{gm['name']}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.parent = root
        mat_f = make_fabric_mat(f"W{w_id}_Mat_{gm['name']}", gm["rgb"], wet=gm["wet"], terry=gm["terry"])
        obj.data.materials.append(mat_f)

        sol = obj.modifiers.new("Solidify", "SOLIDIFY")
        sol.thickness = float(gm["thick"])
        sol.offset = 0.0
        sol.use_rim = True
        g_objs.append((obj, v0, nv))

    return {"root": root, "drum_piv": drum_piv, "g_objs": g_objs}


def apply_frame(asm, pos_f, theta_f):
    asm["drum_piv"].rotation_euler = (0.0, 0.0, -float(theta_f))
    for obj, v0, nv in asm["g_objs"]:
        pts = pos_f[v0:v0 + nv].astype(np.float32)
        obj.data.vertices.foreach_set("co", pts.ravel())
        obj.data.update()


def extract_tiles(exr_path, u_min, u_max, v_min, v_max, targets, tw, th):
    im = bpy.data.images.load(str(exr_path), check_existing=False)
    rw, rh = im.size
    buf = np.empty(rw * rh * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    rgba = buf.reshape(rh, rw, 4)[::-1, :, :]
    rgb = np.maximum(rgba[:, :, :3], 0.0)
    out = {}
    for key, ru0, rv0, ru1, rv1 in targets:
        lx0 = max(0, int(round((ru0 - u_min) / (u_max - u_min) * rw)))
        lx1 = min(rw, int(round((ru1 - u_min) / (u_max - u_min) * rw)))
        ly0 = max(0, int(round((rv0 - v_min) / (v_max - v_min) * rh)))
        ly1 = min(rh, int(round((rv1 - v_min) / (v_max - v_min) * rh)))
        sub = rgb[ly0:ly1, lx0:lx1]
        ys = np.linspace(0, max(sub.shape[0] - 1, 0), th)
        xs = np.linspace(0, max(sub.shape[1] - 1, 0), tw)
        y0i = np.floor(ys).astype(np.int32); y1i = np.minimum(y0i + 1, sub.shape[0] - 1); wy = (ys - y0i)[:, None, None]
        x0i = np.floor(xs).astype(np.int32); x1i = np.minimum(x0i + 1, sub.shape[1] - 1); wx = (xs - x0i)[None, :, None]
        out[key] = (
            sub[y0i][:, x0i] * (1 - wy) * (1 - wx) +
            sub[y0i][:, x1i] * (1 - wy) * wx +
            sub[y1i][:, x0i] * wy * (1 - wx) +
            sub[y1i][:, x1i] * wy * wx
        )
    return out, rw, rh, float(rgb.mean())


def main():
    t0 = time.time()
    args = parse_args()
    sd = Path(args.scene).resolve()
    spec = json.loads(Path(args.spec).resolve().read_text())
    cache = np.load(sd / "proxy/washers_warp_cache.npz")
    wmeta = json.loads((sd / "proxy/washers_warp_meta.json").read_text())

    n_frames = int(cache["frames"])
    fps = float(cache["fps"])
    w2_pos = cache["w2_pos"].astype(np.float32)
    w2_th = cache["w2_th"].astype(np.float32)
    w2_faces = cache["w2_faces"].astype(np.int32)
    w3_tumb_pos = cache["w3_tumb_pos"].astype(np.float32)
    w3_tumb_th = cache["w3_tumb_th"].astype(np.float32)
    w3_spin_pos = cache["w3_spin_pos"].astype(np.float32)
    w3_spin_th = cache["w3_spin_th"].astype(np.float32)
    w3_faces = cache["w3_faces"].astype(np.int32)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(args.samples, gpu_index=args.gpu_index)

    fx, fy = float(spec["fx"]), float(spec["fy"])
    W, H = int(spec["W"]), int(spec["H"])
    row_dir = np.array(spec["row_dir"], np.float64)
    face_n = np.array(spec["face_n"], np.float64)
    up = np.array(spec["up"], np.float64)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens_unit = "MILLIMETERS"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 36.0 * fx
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 0.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    sc = bpy.context.scene
    sc.camera = cam_obj
    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.resolution_percentage = 100
    sc.render.use_border = True
    sc.render.use_crop_to_border = True

    p0 = np.array(spec["p0_cam"], np.float64)
    step = np.array(spec["step_cam"], np.float64)
    mid_row = p0 + 2.0 * step
    for li, (off_r, off_f, off_u, energy, sx, sy) in enumerate([
        (-0.5, 1.35, 1.55, 225.0, 2.8, 0.45),
        ( 1.1, 1.45, 1.55, 195.0, 2.8, 0.45),
        ( 0.1, 1.95, 0.15,  48.0, 3.2, 1.10),
    ]):
        pos_c = mid_row + off_r * row_dir + off_f * face_n + off_u * up
        L = bpy.data.lights.new(f"Fluor_{li}", "AREA")
        L.shape = "RECTANGLE"; L.size = sx; L.size_y = sy; L.energy = energy
        L.color = (1.0, 0.74, 0.42)
        lo = bpy.data.objects.new(f"Fluor_{li}", L)
        bpy.context.collection.objects.link(lo)
        lo.location = cam_to_bl(pos_c)
        aim = cam_to_bl(mid_row) - lo.location
        lo.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()

    active_specs = [w for w in spec["washers"] if w["id"] in (2, 3)]
    w2_spec = next(w for w in active_specs if w["id"] == 2)
    w3_spec = next(w for w in active_specs if w["id"] == 3)

    def make_basis(w):
        c_bl = cam_to_bl(w["center_cam"])
        bx = cam_to_bl(row_dir).normalized()
        by = cam_to_bl(up).normalized()
        bz = cam_to_bl(face_n).normalized()
        if bx.cross(by).dot(bz) < 0:
            bx = -bx
        return Matrix((
            (bx.x, by.x, bz.x, c_bl.x),
            (bx.y, by.y, bz.y, c_bl.y),
            (bx.z, by.z, bz.z, c_bl.z),
            (0.0,  0.0,  0.0,  1.0),
        ))

    asm2 = build_drum_and_garments(2, make_basis(w2_spec), w2_pos[0], w2_faces, wmeta["w2_garments"])
    asm3 = build_drum_and_garments(3, make_basis(w3_spec), w3_tumb_pos[0], w3_faces, wmeta["w3_garments"])
    print(f"[render] built high-res Warp garment drums in Blender ({time.time()-t0:.2f}s)", flush=True)

    tw, th = args.tile_w, args.tile_h
    cols = args.cols
    assert n_frames % cols == 0, f"n_frames={n_frames} must be divisible by cols={cols}"
    rpt = n_frames // cols

    tmp_exr = sd / f"proxy/washer_warp_tmp_p{args.only_pass}_g{args.gpu_index}.exr"
    sc.render.filepath = str(tmp_exr)

    # --- PASS 1: Render Track 0 (W2 tumble) & Track 1 (W3 tumble) simultaneously ---
    p1_lin = None
    if args.only_pass in (0, 1):
        p1_lin = np.zeros((2 * rpt * th, cols * tw, 3), dtype=np.float32)
        u_min = min(w2_spec["roi_uv"][0], w3_spec["roi_uv"][0]) - 0.002
        u_max = max(w2_spec["roi_uv"][2], w3_spec["roi_uv"][2]) + 0.002
        v_min = min(w2_spec["roi_uv"][1], w3_spec["roi_uv"][1]) - 0.002
        v_max = max(w2_spec["roi_uv"][3], w3_spec["roi_uv"][3]) + 0.002
        sc.render.border_min_x = u_min; sc.render.border_max_x = u_max
        sc.render.border_min_y = 1.0 - v_max; sc.render.border_max_y = 1.0 - v_min
        both_targets = [(0, *w2_spec["roi_uv"]), (1, *w3_spec["roi_uv"])]

        t1 = time.time()
        for f in range(n_frames):
            apply_frame(asm2, w2_pos[f], w2_th[f])
            apply_frame(asm3, w3_tumb_pos[f], w3_tumb_th[f])
            bpy.ops.render.render(write_still=True)
            tiles, rw, rh, mu = extract_tiles(tmp_exr, u_min, u_max, v_min, v_max, both_targets, tw, th)
            fc, fr = f % cols, f // cols
            for ti in (0, 1):
                oy, ox = (ti * rpt + fr) * th, fc * tw
                p1_lin[oy:oy + th, ox:ox + tw] = tiles[ti]
            if (f + 1) % 60 == 0 or f == 0:
                print(f"  [Pass 1 GPU{args.gpu_index}] frame {f+1}/{n_frames} ({(time.time()-t1)/(f+1):.2f}s/f, mean={mu:.4f})", flush=True)
        if args.only_pass == 1:
            np.save(sd / "proxy/washers_p1_lin.npy", p1_lin.astype(np.float16))

    # --- PASS 2: Render Track 2 (W3 spin-extract -> FULL STOP -> delayed top-ceiling drop) ---
    p2_lin = None
    if args.only_pass in (0, 2):
        p2_lin = np.zeros((rpt * th, cols * tw, 3), dtype=np.float32)
        u3_min, v3_min, u3_max, v3_max = w3_spec["roi_uv"]
        u3_min -= 0.002; u3_max += 0.002; v3_min -= 0.002; v3_max += 0.002
        sc.render.border_min_x = u3_min; sc.render.border_max_x = u3_max
        sc.render.border_min_y = 1.0 - v3_max; sc.render.border_max_y = 1.0 - v3_min
        w3_target = [(2, *w3_spec["roi_uv"])]

        t2 = time.time()
        for f in range(n_frames):
            apply_frame(asm3, w3_spin_pos[f], w3_spin_th[f])
            bpy.ops.render.render(write_still=True)
            tiles, rw, rh, mu = extract_tiles(tmp_exr, u3_min, u3_max, v3_min, v3_max, w3_target, tw, th)
            fc, fr = f % cols, f // cols
            oy, ox = fr * th, fc * tw
            p2_lin[oy:oy + th, ox:ox + tw] = tiles[2]
            if (f + 1) % 60 == 0 or f == 0:
                print(f"  [Pass 2 GPU{args.gpu_index}] frame {f+1}/{n_frames} ({(time.time()-t2)/(f+1):.2f}s/f, mean={mu:.4f})", flush=True)
        if args.only_pass == 2:
            np.save(sd / "proxy/washers_p2_lin.npy", p2_lin.astype(np.float16))

    if tmp_exr.exists():
        tmp_exr.unlink()

    if args.only_pass == 0:
        atlas_lin = np.vstack([p1_lin, p2_lin])
        np.save(sd / "proxy/washers_atlas_lin.npy", atlas_lin.astype(np.float16))

    if args.only_pass in (0, 1):
        meta = {
            "frames": n_frames,
            "fps": fps,
            "cols": cols,
            "rows_per_track": rpt,
            "tracks": 3,
            "tile": [tw, th],
            "spin_track": {
                "slot": 2,
                "ramp_end": int(round(2.0 * fps)),
                "loop_start": int(round(2.0 * fps)),
                "loop_end": int(round((2.0 + 8.0 / 3.0) * fps)),
                "stop_frame": int(round((2.0 + 8.0 / 3.0 + 2.5 + 0.167) * fps)),
                "drop_start": int(round(7.83 * fps)),
                "end_frame": n_frames - 1,
            },
            "washers": [
                {
                    "id": 2,
                    "slot": 0,
                    "mask_slot": 0,
                    "load": "heavy_darks",
                    "roi_uv": w2_spec["roi_uv"],
                    "center_uv": w2_spec["center_uv"],
                    "led_uv": w2_spec["led_uv"],
                    "poly_uv": w2_spec["poly_uv"],
                    "led_rgb": [0.95, 0.58, 0.12],
                    "phase_off": 0.0,
                    "pause_s": 2.6,
                },
                {
                    "id": 3,
                    "slot": 1,
                    "mask_slot": 1,
                    "spin_slot": 2,
                    "load": "whites_towels",
                    "roi_uv": w3_spec["roi_uv"],
                    "center_uv": w3_spec["center_uv"],
                    "led_uv": w3_spec["led_uv"],
                    "poly_uv": w3_spec["poly_uv"],
                    "led_rgb": [0.22, 0.92, 0.36],
                    "phase_off": 6.8,
                    "pause_s": 2.4,
                },
            ],
        }
        (sd / "proxy/washers_atlas_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[render pass={args.only_pass} gpu={args.gpu_index}] DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
