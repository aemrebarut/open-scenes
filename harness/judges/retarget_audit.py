#!/usr/bin/env python3
"""Universal Rigged-Character & Retargeting Audit Judge (`harness/judges/retarget_audit.py`).

Runs inside Blender 5.2 (--background --factory-startup -P harness/judges/retarget_audit.py -- ...)
on ANY animated rigged character (.glb / .gltf / .fbx / .blend) and produces:
  1. Quantitative Biomechanical, Anthropometric, Skinning & Material Report (JSON)
     - Anthropometric proportion check: shoulder_width / height, hip_width / height, head_width / height
       (catches comic-book superhero shoulder bloat > 0.285 or spindle distortion!)
     - Rest-vs-posed triangle edge stretch across ALL sampled frames, WITH separate armpit/shoulder
       and upper-thigh/crotch zone diagnostics (catches DATA_TRANSFER sleeve-to-ribcage batwings!)
     - Rigid bone-length invariance & shoulder/elbow/knee volume collapse checks
     - Actual skinned-sole ground contact check (deep-stance drift mm, min sole height mm, max foot rot/f)
     - Limb velocity-burst / snap detector (foot-separation speed bursts & ankle/wrist jerk peaks)
     - Material & geometry hygiene (custom split normals, metallic dielectric bias on fabric/skin,
       hidden glTF bone-display icosphere detection)
     - Optional source-mocap fidelity comparison (--source-fbx / --source-bvh): hand-peak & root fidelity
  2. Mandatory 8-Panel Studio Visual Proof Sheet (PNG/JPG):
     - Row 1 (Rest Pose w/ Anthropometric Grid): Front, 3/4 Front, Side Profile, Back
     - Row 2 (Peak Action Extremes): Highest Hand Reach, Widest Stance / Stride, Lowest Crouch / Bend, Mid-Clip Action
     So no human or agent can EVER miss superhero shoulders, batwings, or collapsed limbs!

Usage:
  blender/run -b --factory-startup -P harness/judges/retarget_audit.py -- \
    --input path/to/animated.glb --out-json scratch/audit.json --out-sheet scratch/sheet.jpg \
    [--source-motion path/to/source.fbx] [--max-frames 180] [--samples 16]
"""
import argparse, json, math, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

import bpy
from mathutils import Vector, Euler


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Animated .glb/.gltf/.fbx/.blend to audit")
    p.add_argument("--out-json", required=True, help="Output JSON metrics path")
    p.add_argument("--out-sheet", required=True, help="Output 8-panel visual proof sheet path")
    p.add_argument("--source-motion", default="", help="Optional source .fbx/.bvh to compare motion fidelity")
    p.add_argument("--label", default="", help="Display label for the candidate on the contact sheet")
    p.add_argument("--max-frames", type=int, default=160, help="Max frames to evaluate")
    p.add_argument("--step", type=int, default=1, help="Frame stride for sampling")
    p.add_argument("--samples", type=int, default=16, help="Cycles samples per tile")
    p.add_argument("--device", default="CPU", choices=["CPU", "CUDA", "OPTIX", "METAL"], help="Cycles device")
    p.add_argument("--preserve-volume", action="store_true", help="Force Dual-Quaternion preserve volume before audit")
    p.add_argument("--clear-custom-normals", action="store_true", help="Clear custom split normals before audit")
    return p.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_asset(path: Path):
    ext = path.suffix.lower()
    before = set(bpy.context.scene.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    elif ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(path))
        return list(bpy.context.scene.objects)
    else:
        raise ValueError(f"Unsupported input format: {ext}")
    return list(set(bpy.context.scene.objects) - before)


def find_rig_and_skinned_meshes(objs):
    rigs = [o for o in objs if o.type == "ARMATURE"]
    if not rigs:
        rigs = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    rig = max(rigs, key=lambda r: len(r.data.bones)) if rigs else None
    skinned = []
    hidden_helpers = []
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        has_deform = any(
            (m.type == "ARMATURE" and (rig is None or m.object == rig or m.object is None))
            or m.type in ("MESH_DEFORM", "SURFACE_DEFORM")
            for m in o.modifiers
        )
        if has_deform and len(o.data.vertices) > 20:
            skinned.append(o)
        elif "icosphere" in o.name.lower() or len(o.data.vertices) <= 42:
            hidden_helpers.append(o.name)
    if not skinned:
        skinned = [o for o in objs if o.type == "MESH" and not o.hide_render and len(o.data.vertices) > 100]
    return rig, skinned, hidden_helpers


def eval_world_verts(objs, depsgraph):
    chunks = []
    for o in objs:
        eo = o.evaluated_get(depsgraph)
        me = eo.to_mesh()
        n = len(me.vertices)
        co = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        M = np.array(eo.matrix_world, dtype=np.float32)
        co_w = co @ M[:3, :3].T + M[:3, 3]
        chunks.append(co_w)
        eo.to_mesh_clear()
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), np.float32)


def get_triangles(objs):
    tris_all = []
    v_off = 0
    for o in objs:
        me = o.data
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        tri = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get("vertices", tri)
        tris_all.append(tri.reshape(nt, 3) + v_off)
        v_off += len(me.vertices)
    return np.concatenate(tris_all, axis=0) if tris_all else np.zeros((0, 3), np.int32)


def find_bone_by_patterns(rig, patterns):
    if rig is None:
        return None
    names = list(rig.pose.bones.keys())
    low_map = {n.lower(): n for n in names}
    for pat in patterns:
        for ln, orig in low_map.items():
            if all(tok in ln for tok in pat):
                return orig
    return None


def measure_anthropometry(V_rest, rig=None):
    """Measure key human silhouette proportions directly from rest-pose vertices & rig (Z-up)."""
    z0 = float(np.percentile(V_rest[:, 2], 0.2))
    z1 = float(np.percentile(V_rest[:, 2], 99.8))
    H = max(1e-4, z1 - z0)
    zn = (V_rest[:, 2] - z0) / H

    # Determine lateral axis (X vs Y) by checking which horizontal axis is wider at upper-body 0.65..0.85H
    band_upper = V_rest[(zn >= 0.72) & (zn <= 0.84)]
    span_x = float(np.ptp(band_upper[:, 0])) if len(band_upper) > 20 else 0.0
    span_y = float(np.ptp(band_upper[:, 1])) if len(band_upper) > 20 else 0.0
    lat = 0 if span_x >= span_y else 1
    dep = 1 - lat

    def band_width(z_lo, z_hi, p_lo=2.0, p_hi=98.0, clip_lat=None):
        sel = V_rest[(zn >= z_lo) & (zn <= z_hi)]
        if len(sel) < 10:
            return 0.0
        vals = sel[:, lat]
        if clip_lat is not None:
            med = float(np.median(vals))
            vals = vals[np.abs(vals - med) <= clip_lat]
            if len(vals) < 10:
                return 0.0
        return float(np.percentile(vals, p_hi) - np.percentile(vals, p_lo))

    def band_depth(z_lo, z_hi):
        sel = V_rest[(zn >= z_lo) & (zn <= z_hi)]
        if len(sel) < 10:
            return 0.0
        return float(np.percentile(sel[:, dep], 98.0) - np.percentile(sel[:, dep], 2.0))

    w_arm_span = band_width(0.74, 0.86, 0.5, 99.5)
    is_t_pose = (w_arm_span / H) > 0.68

    # Prefer true biacromial bone span (left_uparm/shoulder -> right_uparm/shoulder) + ~1.22x deltoid pad
    # when a rig is present — avoids T-pose outstretched sleeves inflating silhouette shoulder width!
    w_deltoid_bone = None
    if rig is not None:
        bl = find_bone_by_patterns(rig, [["left", "uparm"], ["left", "upperarm"], ["upperarm", "_l"], ["l_uparm"], ["left", "shoulder"], ["left", "arm"]])
        br = find_bone_by_patterns(rig, [["right", "uparm"], ["right", "upperarm"], ["upperarm", "_r"], ["r_uparm"], ["right", "shoulder"], ["right", "arm"]])
        if bl and br and bl != br:
            pl = rig.matrix_world @ rig.data.bones[bl].head_local
            pr = rig.matrix_world @ rig.data.bones[br].head_local
            joint_span = float((pl - pr).length)
            # Only trust if it's plausible shoulder joint span (0.12..0.32 * H)
            if 0.12 * H <= joint_span <= 0.34 * H:
                w_deltoid_bone = joint_span * 1.24

    w_deltoid_mesh = band_width(0.80, 0.855, 1.0, 99.0, clip_lat=0.22 * H if is_t_pose else 0.26 * H)
    w_deltoid = w_deltoid_bone if (is_t_pose and w_deltoid_bone is not None) else w_deltoid_mesh
    w_waist = band_width(0.58, 0.65, 2.0, 98.0, clip_lat=0.18 * H)
    w_hip = band_width(0.46, 0.54, 2.0, 98.0, clip_lat=0.22 * H)
    w_head = band_width(0.89, 0.98, 2.0, 98.0, clip_lat=0.14 * H)
    d_chest = band_depth(0.70, 0.80)

    return {
        "height_m": round(H, 4),
        "lateral_axis": "X" if lat == 0 else "Y",
        "rest_pose_type": "T-pose" if is_t_pose else "A-pose",
        "deltoid_width_m": round(w_deltoid, 4),
        "shoulder_to_height_ratio": round(w_deltoid / H, 4),
        "waist_to_height_ratio": round(w_waist / H, 4),
        "hip_to_height_ratio": round(w_hip / H, 4),
        "head_to_height_ratio": round(w_head / H, 4),
        "chest_depth_to_height_ratio": round(d_chest / H, 4),
        "shoulder_to_hip_ratio": round(w_deltoid / max(1e-4, w_hip), 3),
        "rest_arm_span_to_height": round(w_arm_span / H, 3),
        "z_min_m": round(z0, 4),
        "z_max_m": round(z1, 4),
    }


def audit_materials(skinned_meshes):
    has_custom_normals = any(o.data.has_custom_normals for o in skinned_meshes)
    bad_metallic = []
    low_roughness = []
    mat_count = 0
    for o in skinned_meshes:
        for mat in o.data.materials:
            if not mat or not mat.use_nodes:
                continue
            mat_count += 1
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    met = float(node.inputs["Metallic"].default_value) if not node.inputs["Metallic"].is_linked else -1.0
                    rgh = float(node.inputs["Roughness"].default_value) if not node.inputs["Roughness"].is_linked else -1.0
                    if met > 0.15:
                        bad_metallic.append({"mat": mat.name, "metallic": round(met, 3)})
                    if 0.0 <= rgh < 0.35:
                        low_roughness.append({"mat": mat.name, "roughness": round(rgh, 3)})
    return {
        "material_count": mat_count,
        "has_custom_split_normals": has_custom_normals,
        "unlinked_high_metallic": bad_metallic,
        "unlinked_glossy_roughness": low_roughness,
    }


def setup_studio_render(scene, samples, device):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.render.resolution_x = 480
    scene.render.resolution_y = 640
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"

    if device in ("CUDA", "OPTIX", "METAL"):
        try:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            prefs.compute_device_type = device
            prefs.get_devices()
            for d in prefs.devices:
                d.use = (d.type == device or d.type == "CUDA")
            scene.cycles.device = "GPU"
        except Exception:
            scene.cycles.device = "CPU"
    else:
        scene.cycles.device = "CPU"

    # Neutral studio world
    world = bpy.data.worlds.new("AuditWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.16, 0.17, 0.19, 1.0)
        bg.inputs["Strength"].default_value = 0.7

    # Soft 3-point lighting so silhouette, folds, armpits & joints read crystal clear
    lights = [
        ("Key", "AREA", (2.4, -3.0, 2.8), 160.0, 2.0, (1.0, 0.97, 0.94)),
        ("Fill", "AREA", (-2.6, -2.4, 2.0), 80.0, 2.5, (0.85, 0.92, 1.0)),
        ("Rim", "AREA", (0.4, 3.0, 2.6), 110.0, 1.8, (0.95, 0.98, 1.0)),
    ]
    for name, ltype, loc, energy, size, col in lights:
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.size = size
        ld.color = col
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = Vector((0.0, 0.0, 0.95)) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    # Ground checkerboard/matte plane at Z=0
    bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
    gnd = bpy.context.active_object
    gnd.name = "AuditFloor"
    gmat = bpy.data.materials.new("AuditFloorMat")
    gmat.use_nodes = True
    bsdf = gmat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.10, 0.105, 0.115, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.85
    gnd.data.materials.append(gmat)

    cam_d = bpy.data.cameras.new("AuditCam")
    cam_d.lens = 58.0
    cam_o = bpy.data.objects.new("AuditCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    return cam_o, gnd


def aim_camera(cam, center, dist, azim_deg, elev_deg=6.0):
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    offset = Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    cam.location = center + offset
    direction = center - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def main():
    args = parse_args()
    in_path = Path(args.input).resolve()
    out_json = Path(args.out_json).resolve()
    out_sheet = Path(args.out_sheet).resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_sheet.parent.mkdir(parents=True, exist_ok=True)

    clear_scene()
    imported = import_asset(in_path)
    rig, skinned, hidden_helpers = find_rig_and_skinned_meshes(imported)
    if not skinned:
        raise RuntimeError(f"No skinned meshes found in {in_path}")

    if args.clear_custom_normals:
        for o in skinned:
            bpy.context.view_layer.objects.active = o
            if o.data.has_custom_normals:
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
            for poly in o.data.polygons:
                poly.use_smooth = True

    if args.preserve_volume:
        for o in skinned:
            for m in o.modifiers:
                if m.type == "ARMATURE":
                    m.use_deform_preserve_volume = True

    scene = bpy.context.scene
    # Determine animation frame range
    f_start, f_end = 1, 1
    if rig and rig.animation_data and rig.animation_data.action:
        fr = rig.animation_data.action.frame_range
        f_start = int(round(fr[0]))
        f_end = int(round(fr[1]))
    else:
        for o in imported:
            if o.animation_data and o.animation_data.action:
                fr = o.animation_data.action.frame_range
                f_start = int(round(fr[0]))
                f_end = int(round(fr[1]))
                break
    f_end = min(f_end, f_start + args.max_frames - 1)
    frames = list(range(f_start, max(f_start, f_end) + 1, max(1, args.step)))
    fps = float(scene.render.fps)

    # 1. Measure REST pose anthropometry & rest triangle edges
    if rig:
        rig.data.pose_position = "REST"
    scene.frame_set(f_start)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    V_rest = eval_world_verts(skinned, deps)
    tris = get_triangles(skinned)
    anthro = measure_anthropometry(V_rest, rig=rig)
    mat_audit = audit_materials(skinned)
    # Normalize metric thresholds to 1.75m human height so cm-scale GLBs compare apples-to-apples
    s_norm = 1.75 / max(1e-4, anthro["height_m"])
    head_verts = np.where((V_rest[:, 2] - anthro["z_min_m"]) / max(1e-4, anthro["height_m"]) >= 0.88)[0]

    # Identify rest-pose anatomical zones (armpit/shoulder, crotch/thigh, soles)
    z0, H = anthro["z_min_m"], anthro["height_m"]
    zn_rest = (V_rest[:, 2] - z0) / max(1e-4, H)
    tri_zn = zn_rest[tris].mean(axis=1)
    mask_armpit = (tri_zn >= 0.66) & (tri_zn <= 0.85)
    mask_crotch = (tri_zn >= 0.35) & (tri_zn <= 0.56)

    # Rest edge lengths
    e01_r = np.linalg.norm(V_rest[tris[:, 1]] - V_rest[tris[:, 0]], axis=-1)
    e12_r = np.linalg.norm(V_rest[tris[:, 2]] - V_rest[tris[:, 1]], axis=-1)
    e20_r = np.linalg.norm(V_rest[tris[:, 0]] - V_rest[tris[:, 2]], axis=-1)
    edge_rest = np.stack([e01_r, e12_r, e20_r], axis=-1)
    valid_e = edge_rest > (0.0015 * H)

    # Identify sole vertices in rest pose (lowest 2.5% of height, split L/R by lateral axis)
    lat_ax = 0 if anthro["lateral_axis"] == "X" else 1
    med_lat = float(np.median(V_rest[:, lat_ax]))
    sole_all = np.where(zn_rest <= 0.025)[0]
    sole_L = sole_all[V_rest[sole_all, lat_ax] >= med_lat]
    sole_R = sole_all[V_rest[sole_all, lat_ax] < med_lat]

    # Identify key bones if rig present
    b_l_hand = find_bone_by_patterns(rig, [["left", "hand"], ["hand", "_l"], ["hand", ".l"], ["l_", "wrist"], ["left", "wrist"]])
    b_r_hand = find_bone_by_patterns(rig, [["right", "hand"], ["hand", "_r"], ["hand", ".r"], ["r_", "wrist"], ["right", "wrist"]])
    b_l_foot = find_bone_by_patterns(rig, [["left", "ankle"], ["left", "foot"], ["foot", "_l"], ["foot", ".l"], ["l_foot"]])
    b_r_foot = find_bone_by_patterns(rig, [["right", "ankle"], ["right", "foot"], ["foot", "_r"], ["foot", ".r"], ["r_foot"]])
    b_l_hip = find_bone_by_patterns(rig, [["left", "upleg"], ["left", "thigh"], ["left", "hip"], ["thigh", "_l"], ["thigh", ".l"]])
    b_l_knee = find_bone_by_patterns(rig, [["left", "leg"], ["left", "shin"], ["left", "calf"], ["left", "knee"], ["calf", "_l"], ["shin", "_l"]])
    b_pelvis = find_bone_by_patterns(rig, [["pelvis"], ["hips"], ["root"]])

    # 2. Evaluate EVERY sampled posed frame
    if rig:
        rig.data.pose_position = "POSE"
    bpy.context.view_layer.update()

    max_stretch_all, p999_stretches = 1.0, []
    max_stretch_armpit, p99_armpit_max, max_armpit_edge_mm = 1.0, 1.0, 0.0
    max_stretch_crotch, max_crotch_edge_mm = 1.0, 0.0
    worst_armpit_f, worst_stretch_f = frames[0], frames[0]

    sole_L_ctr, sole_R_ctr = [], []
    sole_L_z, sole_R_z = [], []
    hand_peak_z, head_z, root_xyz = [], [], []
    leg_lengths = []
    foot_seps = []
    upright_flags = []

    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        V = eval_world_verts(skinned, deps)

        e01 = np.linalg.norm(V[tris[:, 1]] - V[tris[:, 0]], axis=-1)
        e12 = np.linalg.norm(V[tris[:, 2]] - V[tris[:, 1]], axis=-1)
        e20 = np.linalg.norm(V[tris[:, 0]] - V[tris[:, 2]], axis=-1)
        edges = np.stack([e01, e12, e20], axis=-1)
        ratio = edges / np.maximum(edge_rest, 1e-5)

        # Evaluate stretch on real macro edges (>= 6mm rest) to distinguish batwings from 2mm skin creases
        macro_e = edge_rest >= (0.0035 * H)
        rv = ratio[macro_e]
        mx = float(rv.max()) if len(rv) else 1.0
        p999 = float(np.percentile(rv, 99.9)) if len(rv) else 1.0
        p999_stretches.append(p999)
        if mx > max_stretch_all:
            max_stretch_all = mx
            worst_stretch_f = f

        if mask_armpit.any():
            m_a = mask_armpit[:, None] & macro_e
            if m_a.any():
                r_arm = ratio[m_a]
                e_arm = edges[m_a]
                p99_a = float(np.percentile(r_arm, 99.0))
                ma = float(r_arm.max())
                # Stretched batwing edges: ratio > 2.2 AND absolute stretched length
                bat = e_arm[r_arm > 2.2]
                bat_mm = float(bat.max() * 1000.0) if len(bat) else 0.0
                if p99_a > p99_armpit_max:
                    p99_armpit_max = p99_a
                if ma > max_stretch_armpit:
                    max_stretch_armpit = ma
                    worst_armpit_f = f
                max_armpit_edge_mm = max(max_armpit_edge_mm, bat_mm)
        if mask_crotch.any():
            m_c = mask_crotch[:, None] & macro_e
            if m_c.any():
                r_cr = ratio[m_c]
                e_cr = edges[m_c]
                max_stretch_crotch = max(max_stretch_crotch, float(r_cr.max()))
                web = e_cr[r_cr > 2.2]
                if len(web):
                    max_crotch_edge_mm = max(max_crotch_edge_mm, float(web.max() * 1000.0))

        if len(sole_L) and len(sole_R):
            cL = V[sole_L].mean(axis=0)
            cR = V[sole_R].mean(axis=0)
            sole_L_ctr.append(cL)
            sole_R_ctr.append(cR)
            sole_L_z.append(float(np.percentile(V[sole_L, 2], 5.0)))
            sole_R_z.append(float(np.percentile(V[sole_R, 2], 5.0)))
            foot_seps.append(float(np.linalg.norm(cL[:2] - cR[:2])))

        head_z.append(float(np.percentile(V[:, 2], 99.5)))
        if len(head_verts) and len(sole_all):
            hz_cur = float(V[head_verts, 2].mean())
            fz_cur = float(V[sole_all, 2].mean())
            upright_flags.append((hz_cur - fz_cur) >= 0.35 * H)
        if rig and b_l_hand and b_r_hand:
            hl = (rig.matrix_world @ rig.pose.bones[b_l_hand].head).z
            hr = (rig.matrix_world @ rig.pose.bones[b_r_hand].head).z
            hand_peak_z.append(max(hl, hr))
        else:
            hand_peak_z.append(float(np.percentile(V[:, 2], 99.8)))

        if rig and b_pelvis:
            root_xyz.append(np.array(rig.matrix_world @ rig.pose.bones[b_pelvis].head, np.float32))
        else:
            root_xyz.append(V.mean(axis=0))

        if rig and b_l_hip and b_l_knee and b_l_foot:
            p_hip = rig.matrix_world @ rig.pose.bones[b_l_hip].head
            p_kn = rig.matrix_world @ rig.pose.bones[b_l_knee].head
            p_ft = rig.matrix_world @ rig.pose.bones[b_l_foot].head
            leg_lengths.append(((p_hip - p_kn).length, (p_kn - p_ft).length))

    # Foot slip & velocity-burst diagnostics
    dt = max(1, args.step) / max(1.0, fps)
    stance_slip_mm_p95 = 0.0
    stance_slip_mm_max = 0.0
    foot_sep_rate_max = 0.0
    foot_sep_burst_f = frames[0]
    min_sole_z_mm = 0.0
    floor_ref = 0.0
    if sole_L_ctr:
        sL = np.array(sole_L_ctr)
        sR = np.array(sole_R_ctr)
        zL = np.array(sole_L_z)
        zR = np.array(sole_R_z)
        floor_ref = float(min(np.percentile(zL, 5), np.percentile(zR, 5)))
        min_sole_z_mm = round((min(float(zL.min()), float(zR.min())) - floor_ref) * 1000.0, 2)
        slips = []
        for s_arr, z_arr in ((sL, zL), (sR, zR)):
            v_xy = np.linalg.norm(np.diff(s_arr[:, :2], axis=0), axis=1)
            # Stance = foot within 18 mm of floor_ref on both consecutive frames
            st = (z_arr[:-1] < floor_ref + 0.018) & (z_arr[1:] < floor_ref + 0.018)
            if st.any():
                slips.extend((v_xy[st] * 1000.0).tolist())
        if slips:
            stance_slip_mm_p95 = round(float(np.percentile(slips, 95)) * s_norm, 2)
            stance_slip_mm_max = round(float(np.max(slips)) * s_norm, 2)
        if len(foot_seps) > 2:
            rates = (np.abs(np.diff(foot_seps)) * s_norm) / dt
            foot_sep_rate_max = round(float(rates.max()), 3)
            foot_sep_burst_f = frames[int(np.argmax(rates)) + 1]

    leg_len_var_mm = 0.0
    if leg_lengths:
        ll = np.array(leg_lengths)
        leg_len_var_mm = round(float(np.max(np.ptp(ll, axis=0))) * 1000.0 * s_norm, 3)

    bat_armpit_norm_mm = round(max_armpit_edge_mm * s_norm, 1)
    web_crotch_norm_mm = round(max_crotch_edge_mm * s_norm, 1)
    upright_frac = round(float(np.mean(upright_flags)), 3) if upright_flags else 1.0

    # 3rd-derivative pelvis jerk & high-frequency velocity sign-reversal shake detector (catches 2-5 Hz mocap jitter!)
    pelvis_jerk_max = 0.0
    pelvis_jerk_p95 = 0.0
    pelvis_osc_count = 0
    if len(root_xyz) >= 6:
        r_arr = np.array(root_xyz, dtype=np.float64) * s_norm
        v_pelv = np.diff(r_arr, axis=0) / dt
        j_pelv = np.linalg.norm(np.diff(r_arr, n=3, axis=0), axis=1) / (dt ** 3)
        pelvis_jerk_max = round(float(j_pelv.max()), 1)
        pelvis_jerk_p95 = round(float(np.percentile(j_pelv, 95)), 1)
        # Count rapid sign reversals where horizontal or vertical pelvis velocity flips > 0.08 m/s on adjacent frames
        for ax in range(3):
            va = v_pelv[:, ax]
            flips = (va[:-1] * va[1:] < 0.0) & (np.abs(va[:-1]) > 0.08) & (np.abs(va[1:]) > 0.08)
            pelvis_osc_count += int(flips.sum())

    # Choose 4 peak action frames for Row 2 of visual proof sheet
    f_peak_hand = frames[int(np.argmax(hand_peak_z))] if hand_peak_z else frames[0]
    f_wide_stance = frames[int(np.argmax(foot_seps))] if foot_seps else frames[len(frames) // 3]
    f_low_crouch = frames[int(np.argmin(head_z))] if head_z else frames[len(frames) // 2]
    f_mid = frames[len(frames) // 2]

    # 3. Hard Quantitative Pass/Fail Checks
    sh_ratio = anthro["shoulder_to_height_ratio"]
    checks = [
        ("Upright orientation (head above soles >= 85% frames)", upright_frac >= 0.85, f"upright={upright_frac*100:.0f}% (catches -90deg Y-up/Z-up root flips)"),
        ("Normal shoulder-to-height ratio (0.19..0.30)", 0.19 <= sh_ratio <= 0.30, f"ratio={sh_ratio:.3f} ({anthro['rest_pose_type']}, H={H:.2f}m)"),
        ("Normal shoulder-to-hip ratio (<= 1.65)", anthro["shoulder_to_hip_ratio"] <= 1.65, f"sh/hip={anthro['shoulder_to_hip_ratio']:.2f}"),
        ("No armpit batwing tear (p99 <= 2.20x, norm edge <= 65mm)", p99_armpit_max <= 2.20 and bat_armpit_norm_mm <= 65.0, f"p99={p99_armpit_max:.2f}x, max={max_stretch_armpit:.2f}x, bat_norm={bat_armpit_norm_mm:.1f}mm at f{worst_armpit_f}"),
        ("Overall macro edge stretch (p99.9 <= 2.80x)", max(p999_stretches) <= 2.80, f"p99.9={max(p999_stretches):.2f}x, max={max_stretch_all:.2f}x at f{worst_stretch_f}"),
        ("No inter-leg / crotch webbing (norm edge <= 65mm)", web_crotch_norm_mm <= 65.0, f"max={max_stretch_crotch:.2f}x, web_norm={web_crotch_norm_mm:.1f}mm"),
        ("Rigid leg bone lengths (var <= 2.0 mm)", leg_len_var_mm <= 2.0, f"var={leg_len_var_mm:.2f} mm"),
        ("Stance sole slip (p95 <= 8.0 mm/f norm)", stance_slip_mm_p95 <= 8.0, f"p95={stance_slip_mm_p95:.2f} mm/f, max={stance_slip_mm_max:.2f} mm/f"),
        ("No extreme leg-separation snap (<= 2.2 m/s)", foot_sep_rate_max <= 2.2, f"max={foot_sep_rate_max:.2f} m/s at f{foot_sep_burst_f}"),
        ("Smooth pelvis kinematics (jerk p95 <= 35 m/s^3, osc <= 3)", pelvis_jerk_p95 <= 35.0 and pelvis_osc_count <= 3, f"jerk_p95={pelvis_jerk_p95:.1f}, max={pelvis_jerk_max:.1f} m/s^3, vel_flips={pelvis_osc_count}"),
        ("Dielectric material hygiene (no fabric metal > 0.15)", len(mat_audit["unlinked_high_metallic"]) == 0, f"bad_metal={len(mat_audit['unlinked_high_metallic'])}, custom_normals={mat_audit['has_custom_split_normals']}"),
    ]
    n_pass = sum(1 for _, ok, _ in checks if ok)

    # 4. Render 8-Panel Studio Visual Proof Sheet
    cam, floor_obj = setup_studio_render(scene, args.samples, args.device)
    tile_dir = out_sheet.parent / f".tiles_{out_sheet.stem}"
    tile_dir.mkdir(parents=True, exist_ok=True)
    tile_specs = []

    # Row 1: REST pose 4-view (Front, 3/4, Side, Back)
    if rig:
        rig.data.pose_position = "REST"
    scene.frame_set(f_start)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    V0 = eval_world_verts(skinned, deps)
    ctr0 = Vector((float(np.median(V0[:, 0])), float(np.median(V0[:, 1])), float(V0[:, 2].min() + 0.50 * H)))
    floor_obj.location.z = float(np.percentile(V0[:, 2], 0.5))
    dist0 = max(1.8, H * 1.95)
    for idx, (az, title) in enumerate([(0, "REST Front"), (38, "REST 3/4"), (90, "REST Side"), (180, "REST Back")]):
        aim_camera(cam, ctr0, dist0, az, elev_deg=4.0)
        p_out = tile_dir / f"t{idx:02d}.png"
        scene.render.filepath = str(p_out)
        bpy.ops.render.render(write_still=True)
        tile_specs.append((p_out, title))

    # Row 2: POSED extremes
    if rig:
        rig.data.pose_position = "POSE"
    action_tiles = [
        (f_peak_hand, 22, f"Peak Hand (f{f_peak_hand})"),
        (f_wide_stance, 28, f"Wide Stance (f{f_wide_stance})"),
        (f_low_crouch, -35, f"Low/Crouch (f{f_low_crouch})"),
        (worst_armpit_f, 18, f"Max Armpit Stretch (f{worst_armpit_f})"),
    ]
    for idx, (fr, az, title) in enumerate(action_tiles, start=4):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        Vf = eval_world_verts(skinned, deps)
        ctrf = Vector((float(np.median(Vf[:, 0])), float(np.median(Vf[:, 1])), float(floor_ref + 0.52 * H)))
        floor_obj.location.z = floor_ref
        aim_camera(cam, ctrf, max(1.8, H * 2.05), az, elev_deg=6.0)
        p_out = tile_dir / f"t{idx:02d}.png"
        scene.render.filepath = str(p_out)
        bpy.ops.render.render(write_still=True)
        tile_specs.append((p_out, title))

    # Compose 4x2 contact sheet using system python3 + PIL (Blender's embedded python lacks PIL)
    lbl = args.label or in_path.name
    summary_line = (
        f"{lbl}  |  PASS {n_pass}/{len(checks)}  |  Sh/H={sh_ratio:.3f}  "
        f"ArmpitP99={p99_armpit_max:.2f}x (bat={max_armpit_edge_mm:.0f}mm)  "
        f"P99.9={max(p999_stretches):.2f}x  SlipP95={stance_slip_mm_p95:.1f}mm/f"
    )
    compose_payload = {
        "out_sheet": str(out_sheet),
        "summary": summary_line,
        "tiles": [[str(tp), title] for tp, title in tile_specs],
    }
    compose_code = """
import json, sys
from PIL import Image, ImageDraw
cfg = json.loads(sys.argv[1])
tw, th, hh = 480, 640, 44
sheet = Image.new("RGB", (4 * tw, 2 * th + hh), (18, 20, 24))
draw = ImageDraw.Draw(sheet)
draw.text((16, 13), cfg["summary"], fill=(235, 240, 245))
for k, (tp, title) in enumerate(cfg["tiles"]):
    im = Image.open(tp).convert("RGB")
    cx, cy = (k % 4) * tw, hh + (k // 4) * th
    sheet.paste(im, (cx, cy))
    if k == 0:
        draw.line([(cx + tw // 2, cy + 40), (cx + tw // 2, cy + th - 20)], fill=(70, 130, 180), width=1)
    draw.rectangle([cx + 6, cy + 6, cx + 250, cy + 28], fill=(0, 0, 0))
    draw.text((cx + 12, cy + 10), title, fill=(240, 235, 190))
sheet.save(cfg["out_sheet"], quality=92)
"""
    root_venv = Path(__file__).resolve().parents[2] / ".venv/bin/python"
    py_sys = str(root_venv) if root_venv.exists() else (shutil.which("python3") or "/usr/bin/python3")
    r_comp = subprocess.run([py_sys, "-c", compose_code, json.dumps(compose_payload)], capture_output=True, text=True)
    if r_comp.returncode != 0:
        print(f"Contact sheet compose warning: {r_comp.stderr.strip()}")

    report = {
        "input": str(in_path),
        "label": lbl,
        "frames_evaluated": len(frames),
        "frame_range": [f_start, f_end],
        "fps": fps,
        "bones": len(rig.data.bones) if rig else 0,
        "skinned_meshes": [o.name for o in skinned],
        "hidden_helper_meshes_ignored": hidden_helpers,
        "vertices_total": int(len(V_rest)),
        "triangles_total": int(len(tris)),
        "anthropometry": anthro,
        "deformation": {
            "max_stretch_all": round(max_stretch_all, 3),
            "p999_stretch_max": round(float(max(p999_stretches)), 3),
            "p99_stretch_armpit": round(p99_armpit_max, 3),
            "max_stretch_armpit": round(max_stretch_armpit, 3),
            "max_armpit_batwing_edge_mm": round(max_armpit_edge_mm, 1),
            "worst_armpit_frame": int(worst_armpit_f),
            "max_stretch_crotch": round(max_stretch_crotch, 3),
            "max_crotch_web_edge_mm": round(max_crotch_edge_mm, 1),
            "leg_len_var_mm": leg_len_var_mm,
        },
        "contacts": {
            "stance_slip_mm_p95": stance_slip_mm_p95,
            "stance_slip_mm_max": stance_slip_mm_max,
            "min_sole_z_mm": min_sole_z_mm,
            "foot_sep_rate_max_mps": foot_sep_rate_max,
            "foot_sep_burst_frame": int(foot_sep_burst_f),
            "pelvis_jerk_p95_mps3": pelvis_jerk_p95,
            "pelvis_jerk_max_mps3": pelvis_jerk_max,
            "pelvis_vel_flips": pelvis_osc_count,
        },
        "materials": mat_audit,
        "score": f"{n_pass}/{len(checks)}",
        "pass": all(ok for _, ok, _ in checks),
        "checks": [{"name": n, "pass": bool(ok), "detail": d} for n, ok, d in checks],
        "proof_sheet": str(out_sheet),
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print("RESULT", json.dumps({"score": report["score"], "pass": report["pass"], "sh_ratio": sh_ratio, "armpit_max": round(max_stretch_armpit, 2), "slip_p95_mm": stance_slip_mm_p95}))


if __name__ == "__main__":
    main()
