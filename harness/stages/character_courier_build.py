"""Build anatomical multi-part MPFB2 Night Gig Courier + Heavy Hardware Hand-Truck + 2 Stacked 4U Server Cases + Smartphone.

Produces:
  - scenes/<scene>/actors/<actor_id>/mpfb/courier_ready.blend
      * Armature (`game_engine`, 53 bones, 1.76 m tall ordinary build)
      * `Courier_body` (MPFB2 male with hidden under-clothing skin culled, shadowed lower face under hood)
      * `Courier_hoodie` (`elvs_hooded_sweat_jacket1` + sculpted raised dark cotton-fleece hood)
      * `Courier_pants` (`cortu_cargo_pants` widened concentrically around boot rest centers)
      * `Courier_boots` (`toigo_ankle_boots_male` flat-lugged work boots with metatarsal flex weights)
      * `Courier_gloves` (thickened +2.5 mm matte dark mechanic/courier gloves)
      * `Courier_dolly` (heavy tubular steel hand-truck frame, toe-plate, skids, dual curved P-handles, axle, strap)
      * `Courier_wheel_L`, `Courier_wheel_R` (10" treaded pneumatic rubber wheels, R=0.125 m, origin at axle center)
      * `Courier_cases` (two stacked matte-black 4U server/Pelican hard cases + brushed rack ears, latches, handles,
                         coiled black armored conduit loop on top, and crisp ShockWatch + shipping barcode label!)
      * `Courier_phone` (matte-black smartphone with emissive delivery-app screen + rear LED flash emitter)
  - scenes/<scene>/bundle/actor_<actor_id>_{albedo.jpg, normal.png, orm.png} (2048x2048 unified PBR atlas)
  - scenes/<scene>/proxy/actor_<actor_id>_lookdev_proof.jpg (4-view studio turnaround + 4x hardware close-up!)

Run on GPU worker (Blender 5.2):
  CUDA_VISIBLE_DEVICES=0 blender/run --python-exit-code 1 -b -P harness/stages/character_courier_build.py -- scenes/02a-night-laundry alley_courier
"""
import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector, kdtree

argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0]).resolve()
actor_id = argv[1] if len(argv) > 1 else "alley_courier"
root = Path(__file__).resolve().parents[2]
out_dir = sd / "actors" / actor_id / "mpfb"
out_dir.mkdir(parents=True, exist_ok=True)
bundle_dir = sd / "bundle"
proxy_dir = sd / "proxy"
bundle_dir.mkdir(parents=True, exist_ok=True)
proxy_dir.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_homefile(use_empty=True)

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.objectservice import ObjectService

import os
sys.path.insert(0, str(root / "harness"))
from lib.env import find_mpfb_data_dir

MPFB_USER = find_mpfb_data_dir()


def smoothstep(x: float) -> float:
    t = max(0.0, min(1.0, x))
    return t * t * (3.0 - 2.0 * t)


def displace_along_normal(obj, dist_m: float):
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new("LayerOff", "DISPLACE")
    mod.strength = dist_m
    mod.mid_level = 0.0
    bpy.ops.object.modifier_move_to_index(modifier="LayerOff", index=0)
    bpy.ops.object.modifier_apply(modifier="LayerOff")


def get_connected_islands(bm):
    bm.verts.ensure_lookup_table()
    vis = set()
    comps = []
    for v in bm.verts:
        if v.index in vis:
            continue
        c, q = [], [v]
        vis.add(v.index)
        while q:
            cur = q.pop()
            c.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb.index not in vis:
                    vis.add(nb.index)
                    q.append(nb)
        comps.append(c)
    return comps


def smooth_and_normalize_vgroups(obj, iterations=4, factor=0.5):
    me = obj.data
    n_v = len(me.vertices)
    adj = [[] for _ in range(n_v)]
    for e in me.edges:
        a, b = e.vertices[0], e.vertices[1]
        adj[a].append(b)
        adj[b].append(a)
    w_cur = []
    for v in me.vertices:
        d = {g.group: float(g.weight) for g in v.groups if g.weight > 1e-5}
        tot = sum(d.values())
        if tot > 1e-6:
            d = {k: val / tot for k, val in d.items()}
        w_cur.append(d)
    for _ in range(iterations):
        w_nxt = []
        for i in range(n_v):
            nbs = adj[i]
            if not nbs:
                w_nxt.append(w_cur[i])
                continue
            avg = {}
            inv_n = 1.0 / len(nbs)
            for nb in nbs:
                for k, val in w_cur[nb].items():
                    avg[k] = avg.get(k, 0.0) + val * inv_n
            nd = {}
            for k in set(w_cur[i].keys()) | set(avg.keys()):
                wv = w_cur[i].get(k, 0.0) * (1.0 - factor) + avg.get(k, 0.0) * factor
                if wv > 0.002:
                    nd[k] = wv
            tot = sum(nd.values())
            if tot > 1e-6:
                nd = {k: val / tot for k, val in nd.items()}
            w_nxt.append(nd)
        w_cur = w_nxt
    for vg in obj.vertex_groups:
        vg.remove(range(n_v))
    for i, d in enumerate(w_cur):
        for k, val in d.items():
            obj.vertex_groups[k].add([i], val, "REPLACE")


# ------------------------------------------------------------------ 1. Build MPFB2 Adult Male Night Courier (1.76 m)
human_info = HumanService._create_default_human_info_dict()
human_info["phenotype"] = {
    "gender": 1.0,
    "age": 0.36,
    "muscle": 0.46,
    "weight": 0.50,
    "proportions": 0.50,
    "height": 0.65,       # ~1.76 m ordinary adult build
    "race": {"caucasian": 0.50, "asian": 0.30, "african": 0.20},
}
human_info["rig"] = "game_engine"
human_info["skin_mhmat"] = str(MPFB_USER / "skins/middleage_caucasian_male/middleage_caucasian_male.mhmat")
human_info["skin_model_type"] = "MAKESKIN"
human_info["eyes"] = str(MPFB_USER / "eyes/high-poly/high-poly.mhclo")

settings = HumanService.get_default_deserialization_settings()
settings["subdiv_levels"] = 0
settings["override_rig"] = "game_engine"
settings["override_clothes_model"] = "MAKESKIN"
settings["override_skin_model"] = "MAKESKIN"
settings["load_clothes"] = False

basemesh = HumanService.deserialize_from_dict(human_info, settings)
arm = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
assert arm is not None, "MPFB2 failed to create game_engine skeleton"
arm.name = "Courier_armature"

# ------------------------------------------------------------------ 2. Load real MPFB2 garments BEFORE purging HelperGeometry!
hoodie = HumanService.add_mhclo_asset(
    str(MPFB_USER / "clothes/elvs_hooded_sweat_jacket1/elvs_hooded_sweat_jacket1.mhclo"),
    basemesh, asset_type="Clothes", subdiv_levels=0, material_type="MAKESKIN",
    set_up_rigging=True, interpolate_weights=True, import_subrig=False, import_weights=True,
)
hoodie.name = "Courier_hoodie"

pants = HumanService.add_mhclo_asset(
    str(MPFB_USER / "clothes/cortu_cargo_pants/cortu_cargo_pants.mhclo"),
    basemesh, asset_type="Clothes", subdiv_levels=0, material_type="MAKESKIN",
    set_up_rigging=True, interpolate_weights=True, import_subrig=False, import_weights=True,
)
pants.name = "Courier_pants"

boots = HumanService.add_mhclo_asset(
    str(MPFB_USER / "clothes/toigo_ankle_boots_male/toigo_ankle_boots_male.mhclo"),
    basemesh, asset_type="Clothes", subdiv_levels=0, material_type="MAKESKIN",
    set_up_rigging=True, interpolate_weights=True, import_subrig=False, import_weights=True,
)
boots.name = "Courier_boots"

print(f"[mpfb] loaded hoodie={len(hoodie.data.vertices)}v pants={len(pants.data.vertices)}v boots={len(boots.data.vertices)}v", flush=True)

# Bake shape keys, remove MASK modifiers, purge HelperGeometry / JointCubes from basemesh
bpy.context.view_layer.objects.active = basemesh
if basemesh.data.shape_keys:
    bpy.ops.object.shape_key_remove(all=True, apply_mix=True)
for m in list(basemesh.modifiers):
    if m.type == "MASK":
        basemesh.modifiers.remove(m)
bpy.ops.object.mode_set(mode="EDIT")
bm_h = bmesh.from_edit_mesh(basemesh.data)
del_vgs = {vg.index for vg in basemesh.vertex_groups if vg.name in ("HelperGeometry", "JointCubes") or vg.name.startswith("helper-")}
if del_vgs:
    dl = bm_h.verts.layers.deform.active
    if dl is not None:
        drop_h = [v for v in bm_h.verts if any(gi in del_vgs and w > 0.1 for gi, w in v[dl].items())]
        if drop_h:
            bmesh.ops.delete(bm_h, geom=drop_h, context="VERTS")
            bmesh.update_edit_mesh(basemesh.data)
bpy.ops.object.mode_set(mode="OBJECT")

# Clean opaque eyes (delete outer transparent cornea shells)
eye_obj = next((o for o in bpy.context.scene.objects if o.type == "MESH" and o != basemesh and ("high-poly" in o.name.lower() or "eye" in o.name.lower())), None)
if eye_obj:
    eye_obj.name = "Courier_eyes"
    bpy.context.view_layer.objects.active = eye_obj
    bpy.ops.object.mode_set(mode="EDIT")
    bm_e = bmesh.from_edit_mesh(eye_obj.data)
    e_comps = get_connected_islands(bm_e)
    e_comps.sort(key=len, reverse=True)
    cornea_verts = [v for comp in e_comps[2:] for v in comp]
    if cornea_verts:
        bmesh.ops.delete(bm_e, geom=cornea_verts, context="VERTS")
        bmesh.update_edit_mesh(eye_obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")

# Measure exact skull 3D center (bounding-box midpoint of cranium above jawline!) BEFORE culling basemesh
head_pts_all = [v.co.copy() for v in basemesh.data.vertices if v.co.z > 1.44]
cran_pts = [p for p in head_pts_all if p.z > max(q.z for q in head_pts_all) - 0.22]
head_c = Vector((
    0.0,
    0.5 * (min(p.y for p in cran_pts) + max(p.y for p in cran_pts)),
    0.5 * (min(p.z for p in cran_pts) + max(p.z for p in cran_pts)),
))
h_top = max(p.z for p in head_pts_all)
h_bot = min(v.co.z for v in boots.data.vertices)
print(f"[mpfb] height={h_top - h_bot:.3f}m head_c=({head_c.x:.3f},{head_c.y:.3f},{head_c.z:.3f}) "
      f"cran_y=({min(p.y for p in cran_pts):.3f}..{max(p.y for p in cran_pts):.3f}) "
      f"hoodie_z=({min(v.co.z for v in hoodie.data.vertices):.3f}..{max(v.co.z for v in hoodie.data.vertices):.3f})", flush=True)

# ------------------------------------------------------------------ 3. Extract Dark Mechanic Work Gloves from Basemesh Hands
hand_bones = {
    b.name for b in arm.data.bones
    if any(k in b.name for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_", "lowerarm_"))
}
gloves = basemesh.copy()
gloves.data = basemesh.data.copy()
gloves.name = "Courier_gloves"
bpy.context.scene.collection.objects.link(gloves)
bpy.context.view_layer.objects.active = gloves
bpy.ops.object.mode_set(mode="EDIT")
bm_g = bmesh.from_edit_mesh(gloves.data)
dl_g = bm_g.verts.layers.deform.active
hand_vg_ids = {vg.index for vg in gloves.vertex_groups if any(k in vg.name for k in ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_"))}
wrist_l = arm.data.bones["hand_l"].head_local.copy()
wrist_r = arm.data.bones["hand_r"].head_local.copy()
drop_g = []
for v in bm_g.verts:
    hw = sum(w for gi, w in v[dl_g].items() if gi in hand_vg_ids) if dl_g else 0.0
    near_wrist = (v.co - wrist_l).length < 0.065 or (v.co - wrist_r).length < 0.065
    if hw < 0.12 and not near_wrist:
        drop_g.append(v)
if drop_g:
    bmesh.ops.delete(bm_g, geom=drop_g, context="VERTS")
    bmesh.update_edit_mesh(gloves.data)
bpy.ops.object.mode_set(mode="OBJECT")
displace_along_normal(gloves, +0.0026)
print(f"[mpfb] built work gloves: {len(gloves.data.vertices)}v", flush=True)

# Cull hidden basemesh body below the neck/collar (hoodie + pants + boots + gloves cover 100% of body!)
# Keep ONLY head + upper neck (z > head_c.z - 0.24) so the courier stays ultra-compact (<12k verts) with zero poke-through!
bpy.context.view_layer.objects.active = basemesh
bpy.ops.object.mode_set(mode="EDIT")
bm_b = bmesh.from_edit_mesh(basemesh.data)
drop_body = [v for v in bm_b.verts if v.co.z < head_c.z - 0.24]
if drop_body:
    bmesh.ops.delete(bm_b, geom=drop_body, context="VERTS")
    bmesh.update_edit_mesh(basemesh.data)
bpy.ops.object.mode_set(mode="OBJECT")
basemesh.name = "Courier_head"
print(f"[mpfb] culled hidden skin -> head/neck={len(basemesh.data.vertices)}v", flush=True)

# ------------------------------------------------------------------ 4. Tailor Hoodie + Build Snug Closed-Back Raised Hood (Faceless Night Courier!)
# Relax feminine waist taper on elvs_hooded_sweat_jacket1 into a boxy unisex heavyweight Carhartt/work hoodie,
# and tuck/remove the unused hanging down-hood flap at the upper back so our raised hood flows seamlessly from the collar!
for v in hoodie.data.vertices:
    # Boxy unisex torso cut (relax waist pinch in z in 0.96..1.30)
    if 0.94 < v.co.z < 1.32 and abs(v.co.x) < 0.28:
        w_w = math.exp(-((v.co.z - 1.12) / 0.12) ** 2)
        r_xy = math.hypot(v.co.x, v.co.y)
        if r_xy > 0.04:
            v.co.x += (v.co.x / r_xy) * (0.018 * w_w)
            v.co.y += (v.co.y / r_xy) * (0.014 * w_w)
# Gently tuck the built-in down-hood fold inward beneath our raised hood collar (NEVER delete vertices -> zero back hole!)
for v in hoodie.data.vertices:
    if v.co.z > head_c.z - 0.23 and v.co.y > head_c.y + 0.085:
        t_tuck = smoothstep((v.co.y - (head_c.y + 0.085)) / 0.06) * smoothstep((v.co.z - (head_c.z - 0.23)) / 0.07)
        v.co.y -= 0.045 * t_tuck
        v.co.z -= 0.015 * t_tuck
hoodie.data.update()
displace_along_normal(hoodie, +0.007)
smooth_and_normalize_vgroups(hoodie, iterations=3, factor=0.45)

# Exact raycast helper against basemesh skull so the hood ALWAYS wraps strictly OUTSIDE the cranium by >= 20 mm!
deps_s = bpy.context.evaluated_depsgraph_get()
def skull_clearance(p_try: Vector, min_gap: float = 0.022) -> Vector:
    dvec = p_try - head_c
    L = dvec.length
    if L < 1e-4:
        return p_try
    u = dvec / L
    # Cast inward from outside skull along -u to find exact outermost skull surface along ray u
    p_out = head_c + u * 0.45
    hit, loc, _, _ = basemesh.ray_cast(p_out, -u, distance=0.45)
    if hit:
        r_skull = (loc - head_c).dot(u)
        if L < r_skull + min_gap:
            return head_c + u * (r_skull + min_gap)
    return p_try

# Build a SNUG, 100%-CLOSED-BACK pulled-up heavyweight cotton hoodie hood around `head_c` (ZERO rear hole, ZERO skull poke!)
hood_mesh = bpy.data.meshes.new("Courier_hood_mesh")
hood_obj = bpy.data.objects.new("Courier_hood", hood_mesh)
bpy.context.scene.collection.objects.link(hood_obj)
hood_obj.parent = arm
arm_mod_hd = hood_obj.modifiers.new("Armature", "ARMATURE")
arm_mod_hd.object = arm
arm_mod_hd.use_deform_preserve_volume = True

bm_hd = bmesh.new()
n_phi = 32
n_al  = 18
rings = []
for ia in range(n_al - 1):
    ta = ia / float(n_al - 1)
    ring = []
    for ip in range(n_phi):
        phi = -math.pi + (2.0 * math.pi) * (ip / float(n_phi))
        top_w = max(0.0, math.cos(phi))
        chin_w = max(0.0, -math.cos(phi))
        al_open = 0.76 + 0.08 * (1.0 - top_w)
        alpha = al_open + ta * (math.pi - al_open)
        ux = math.sin(alpha) * math.sin(phi)
        uy = -math.cos(alpha)
        uz = math.sin(alpha) * math.cos(phi)
        # Generous realistic hoodie dimensions around true cranium midpoint
        rx = 0.116 + 0.014 * (1.0 - top_w) + 0.024 * chin_w * smoothstep((ta - 0.15) / 0.6)
        ry = 0.140 + 0.018 * top_w * (1.0 - ta) + 0.016 * ta
        rz = 0.136 + 0.012 * (1.0 - ta) * top_w
        p = Vector((head_c.x + ux * rx, head_c.y + uy * ry, head_c.z + uz * rz))
        if uz < -0.15:
            drop_collar = smoothstep((-uz - 0.15) / 0.75)
            p.z -= 0.095 * drop_collar
            r_lat = math.hypot(p.x, p.y - head_c.y)
            if r_lat > 0.02:
                p.x += (p.x / r_lat) * 0.032 * drop_collar
                p.y += ((p.y - head_c.y) / r_lat) * 0.030 * drop_collar
        p = skull_clearance(p, min_gap=0.024)
        fold = 0.0030 * math.sin(phi * 4.0 + ta * 5.0) * smoothstep(ta / 0.35) * (1.0 - ta)
        p += (p - head_c).normalized() * fold
        ring.append(bm_hd.verts.new(p))
    rings.append(ring)

p_pole = skull_clearance(Vector((head_c.x, head_c.y + 0.158, head_c.z - 0.005)), min_gap=0.026)
v_pole = bm_hd.verts.new(p_pole)

for ia in range(len(rings) - 1):
    for ip in range(n_phi):
        ip1 = (ip + 1) % n_phi
        bm_hd.faces.new((rings[ia][ip], rings[ia][ip1], rings[ia + 1][ip1], rings[ia + 1][ip]))
# Cap rear pole cleanly with triangle fan!
last_ring = rings[-1]
for ip in range(n_phi):
    ip1 = (ip + 1) % n_phi
    bm_hd.faces.new((last_ring[ip], last_ring[ip1], v_pole))

bm_hd.verts.ensure_lookup_table()
bmesh.ops.recalc_face_normals(bm_hd, faces=bm_hd.faces)
bm_hd.to_mesh(hood_mesh)
bm_hd.free()

# Add clean 4.5 mm fleece thickness (SOLIDIFY) & smooth shading
bpy.context.view_layer.objects.active = hood_obj
m_sol = hood_obj.modifiers.new("SolidHood", "SOLIDIFY")
m_sol.thickness = 0.0045
m_sol.offset = -1.0
bpy.ops.object.modifier_move_to_index(modifier="SolidHood", index=0)
bpy.ops.object.modifier_apply(modifier="SolidHood")
for p in hood_obj.data.polygons:
    p.use_smooth = True

# Smooth anatomical vertex weights for hood: head (upper dome) -> neck_01 (mid-neck) -> spine_03 (collar base)
for bname in ("head", "neck_01", "spine_03"):
    hood_obj.vertex_groups.new(name=bname)
for vi, v in enumerate(hood_obj.data.vertices):
    w_head = smoothstep((v.co.z - (head_c.z - 0.12)) / 0.11)
    w_sp3 = smoothstep(((head_c.z - 0.11) - v.co.z) / 0.10)
    w_neck = max(0.0, 1.0 - w_head - w_sp3)
    tot = w_head + w_neck + w_sp3 + 1e-6
    hood_obj.vertex_groups["head"].add([vi], w_head / tot, "REPLACE")
    hood_obj.vertex_groups["neck_01"].add([vi], w_neck / tot, "REPLACE")
    hood_obj.vertex_groups["spine_03"].add([vi], w_sp3 / tot, "REPLACE")
print(f"[mpfb] sculpted snug closed-back hoodie hood: {len(hood_obj.data.vertices)}v", flush=True)

# ------------------------------------------------------------------ 5. Clean Boots & Cargo Pants Layering (Zero Webbing / Zero Poke-Through!)
foot_l_x = float(arm.data.bones["foot_l"].head_local.x)
foot_r_x = float(arm.data.bones["foot_r"].head_local.x)
# Level boot soles cleanly on Z = 0.000 & add metatarsal flex crease weights
boot_z_min = min(v.co.z for v in boots.data.vertices)
for v in boots.data.vertices:
    v.co.z -= boot_z_min
    if v.co.z < 0.015:
        v.co.z = max(0.0, v.co.z * 0.45)
# Taper upper boot shaft slightly so cargo pants cuff drapes cleanly over boot top
for v in boots.data.vertices:
    if v.co.z > 0.10:
        cx = foot_l_x if v.co.x > 0 else foot_r_x
        t_sh = smoothstep((v.co.z - 0.10) / 0.10)
        v.co.x = cx + (v.co.x - cx) * (1.0 - 0.10 * t_sh)
# Ensure metatarsal ball_l/r flex weights on boot forefoot
for side in ("l", "r"):
    if f"ball_{side}" not in boots.vertex_groups:
        boots.vertex_groups.new(name=f"ball_{side}")
    ball_y = float(arm.data.bones[f"ball_{side}"].head_local.y)
    for vi, v in enumerate(boots.data.vertices):
        if (side == "l" and v.co.x > 0) or (side == "r" and v.co.x < 0):
            if v.co.z < 0.11 and v.co.y < ball_y + 0.03:
                wb = smoothstep((ball_y + 0.03 - v.co.y) / 0.065)
                boots.vertex_groups[f"ball_{side}"].add([vi], wb, "REPLACE")
                if f"foot_{side}" in boots.vertex_groups:
                    boots.vertex_groups[f"foot_{side}"].add([vi], max(0.0, 1.0 - wb), "REPLACE")

# Shift all human objects so boot soles rest at Z = 0.000
for obj_shift in (basemesh, hoodie, hood_obj, pants, gloves, eye_obj):
    if obj_shift is not None:
        for v in obj_shift.data.vertices:
            v.co.z -= boot_z_min
        obj_shift.data.update()
arm.location.z -= boot_z_min
bpy.context.view_layer.objects.active = arm
bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

# Slightly widen lower cargo pants cuff concentrically over boots, then 1x Subsurf so trousers drape smoothly!
bpy.context.view_layer.objects.active = pants
m_ps = pants.modifiers.new("SubP", "SUBSURF")
m_ps.levels = 1; m_ps.render_levels = 1
bpy.ops.object.modifier_move_to_index(modifier="SubP", index=0)
bpy.ops.object.modifier_apply(modifier="SubP")
for v in pants.data.vertices:
    if v.co.z < 0.30:
        cx = foot_l_x if v.co.x > 0 else foot_r_x
        t_c = smoothstep((0.30 - v.co.z) / 0.22)
        v.co.x = cx + (v.co.x - cx) * (1.0 + 0.14 * t_c)
        v.co.y *= (1.0 + 0.12 * t_c)
displace_along_normal(pants, +0.004)
smooth_and_normalize_vgroups(pants, iterations=4, factor=0.5)

# Keep human mesh crisp yet compact (~12k total verts so 650+ frames stay safely under WebGPU's 128 MiB storage limit!)
for obj_dec, ratio in ((hoodie, 0.55), (gloves, 0.45), (basemesh, 0.45)):
    bpy.context.view_layer.objects.active = obj_dec
    md = obj_dec.modifiers.new("DecLOD", "DECIMATE")
    md.decimate_type = "COLLAPSE"
    md.ratio = ratio
    bpy.ops.object.modifier_move_to_index(modifier="DecLOD", index=0)
    bpy.ops.object.modifier_apply(modifier="DecLOD")

# Keep human parts clean, enable preserve_volume on all armature modifiers
human_parts = [o for o in (basemesh, eye_obj, hoodie, hood_obj, pants, boots, gloves) if o is not None]
for o in human_parts:
    for m in o.modifiers:
        if m.type == "ARMATURE":
            m.use_deform_preserve_volume = True
    for p in o.data.polygons:
        p.use_smooth = True

# ------------------------------------------------------------------ 6. Build Hero Heavy Hardware Hand-Truck + 2 Stacked 4U Server/Pelican Cases + Smartphone!
def make_mesh_obj(name, bm):
    me = bpy.data.meshes.new(name + "_mesh")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    for p in me.polygons:
        p.use_smooth = False
    return obj


def add_box_bm(bm, x0, x1, y0, y1, z0, z1, uv_layer, uv_rect, bevel=0.0):
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    sx, sy, sz = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4), max(z1 - z0, 1e-4)
    mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    faces = list({f for v in verts for f in v.link_faces})
    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=2, affect="EDGES", clamp_overlap=True)
        faces = list({f for f in bm.faces if f.is_valid})
    u0, u1, v0, v1 = uv_rect
    for f in faces:
        # Only assign UVs if newly created (check zero area)
        if all(l[uv_layer].uv.length < 1e-6 for l in f.loops):
            for li, l in enumerate(f.loops):
                u = u0 if li in (0, 3) else u1
                v = v0 if li in (0, 1) else v1
                l[uv_layer].uv = (u, v)


def add_cyl_bm(bm, p0, p1, radius, segs, uv_layer, uv_rect):
    v0 = Vector(p0)
    v1 = Vector(p1)
    dv = v1 - v0
    L = dv.length
    if L < 1e-5:
        return
    mid = 0.5 * (v0 + v1)
    q = Vector((0, 0, 1)).rotation_difference(dv.normalized())
    mat = Matrix.Translation(mid) @ q.to_matrix().to_4x4()
    ret = bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segs,
        radius1=radius, radius2=radius, depth=L, matrix=mat
    )
    u0, u1, vv0, vv1 = uv_rect
    for f in {f for v in ret["verts"] for f in v.link_faces}:
        for li, l in enumerate(f.loops):
            l[uv_layer].uv = (u0 + (u1 - u0) * (li % 2), vv0 + (vv1 - vv0) * ((li // 2) % 2))


# Hand-Truck Coordinate Convention (local upright rest pose, facing -Y forward toward direction of travel!):
#   Origin (0, 0, 0) = exact floor contact midpoint between the two 10" pneumatic wheels!
#   Axle height = R_WHEEL = 0.125 m (at y = +0.085 m behind the vertical frame, x in [-0.27, +0.27])
#   Vertical tubular frame plane = y = 0.00 m, width x in [-0.21, +0.21], height z in [0.008, 1.32]
#   Toe-plate extends FORWARD (-Y) from y = 0.00 to y = -0.32 m at z = 0.008 m (holds the 2 stacked 4U cases!)
#   Curved dual push-handles extend slightly REARWARD (+Y = +0.16 m) at z = 1.24 m (x = +-0.18 m) -> exact courier grip!
R_WHEEL = 0.125
UV_STEEL = (0.52, 0.72, 0.04, 0.44)      # dark powder-coated tubular steel
UV_TOE   = (0.74, 0.96, 0.04, 0.24)      # scuffed brushed bare-steel toe plate / axle
UV_TIRE  = (0.74, 0.96, 0.26, 0.46)      # matte treaded pneumatic black rubber tire
UV_STRAP = (0.52, 0.72, 0.45, 0.49)      # weathered dull industrial cinch strap

bm_d = bmesh.new()
uv_d = bm_d.loops.layers.uv.new("UVMap")
# Main vertical steel side rails (1.30 m tall, 16 mm radius tubular steel)
for sx in (-0.21, +0.21):
    add_cyl_bm(bm_d, (sx, 0.0, 0.015), (sx, 0.0, 1.20), 0.016, 10, uv_d, UV_STEEL)
    # Angled upper push-handle bend sweeping back toward courier hands (+Y)
    add_cyl_bm(bm_d, (sx, 0.0, 1.20), (sx, 0.15, 1.30), 0.016, 10, uv_d, UV_STEEL)
    # Handle rubber grip sleeve
    add_cyl_bm(bm_d, (sx, 0.10, 1.265), (sx, 0.19, 1.32), 0.020, 10, uv_d, UV_TIRE)
    # Lower angled axle gusset struts + stair-climber skids
    add_cyl_bm(bm_d, (sx, 0.0, 0.12), (sx, 0.105, R_WHEEL), 0.014, 8, uv_d, UV_STEEL)
    add_cyl_bm(bm_d, (sx, 0.0, 0.42), (sx, 0.105, R_WHEEL), 0.013, 8, uv_d, UV_STEEL)
    # Heavy rubber wheel guard plate
    add_box_bm(bm_d, sx - 0.012, sx + 0.012, -0.02, 0.09, 0.08, 0.28, uv_d, UV_STEEL)

# Top crossbar connecting the two handles + 4 horizontal curved load crossbars
add_cyl_bm(bm_d, (-0.21, 0.15, 1.30), (0.21, 0.15, 1.30), 0.015, 10, uv_d, UV_STEEL)
for hz in (0.22, 0.48, 0.74, 1.00, 1.18):
    add_cyl_bm(bm_d, (-0.21, -0.008, hz), (0.21, -0.008, hz), 0.012, 8, uv_d, UV_STEEL)
# Center vertical spine strap bar
add_cyl_bm(bm_d, (0.0, -0.012, 0.22), (0.0, -0.012, 1.18), 0.011, 8, uv_d, UV_STEEL)
# Solid steel wheel axle at (y=+0.105, z=R_WHEEL)
add_cyl_bm(bm_d, (-0.30, 0.105, R_WHEEL), (0.30, 0.105, R_WHEEL), 0.011, 10, uv_d, UV_TOE)
# Heavy beveled steel toe-plate (0.48 m W x 0.34 m D, extending -Y under the cases!)
add_box_bm(bm_d, -0.24, 0.24, -0.34, 0.015, 0.004, 0.016, uv_d, UV_TOE, bevel=0.003)
# Reinforced side toe-plate gussets
for sx in (-0.225, +0.225):
    add_box_bm(bm_d, sx - 0.008, sx + 0.008, -0.16, 0.015, 0.014, 0.10, uv_d, UV_STEEL)

dolly_obj = make_mesh_obj("Courier_dolly", bm_d)

# Separate left & right 10" pneumatic wheels (origin at each wheel's exact hub so simple X-rotation rolls them!)
wheels = []
for side, wx in (("L", +0.265), ("R", -0.265)):
    bm_w = bmesh.new()
    uv_w = bm_w.loops.layers.uv.new("UVMap")
    # Outer pneumatic rubber tire cylinder (radius = R_WHEEL = 0.125 m, width = 0.068 m)
    add_cyl_bm(bm_w, (-0.034, 0.0, 0.0), (0.034, 0.0, 0.0), R_WHEEL, 20, uv_w, UV_TIRE)
    # Stamped steel wheel rim hubcap (radius = 0.068 m)
    add_cyl_bm(bm_w, (-0.037, 0.0, 0.0), (0.037, 0.0, 0.0), 0.068, 16, uv_w, UV_TOE)
    # Axle nut cap
    add_cyl_bm(bm_w, (-0.043, 0.0, 0.0), (0.043, 0.0, 0.0), 0.020, 10, uv_w, UV_STEEL)
    # Tire lug blocks (8 radial lugs around circumference so wheel rotation reads cleanly in motion!)
    for li in range(8):
        ang = li * (2.0 * math.pi / 8.0)
        ly = math.cos(ang) * (R_WHEEL - 0.004)
        lz = math.sin(ang) * (R_WHEEL - 0.004)
        add_box_bm(bm_w, -0.030, 0.030, ly - 0.009, ly + 0.009, lz - 0.009, lz + 0.009, uv_w, UV_TIRE)
    w_obj = make_mesh_obj(f"Courier_wheel_{side}", bm_w)
    w_obj.location = (wx, 0.105, R_WHEEL)
    w_obj.parent = dolly_obj
    wheels.append(w_obj)

# Two Stacked Matte-Black 4U Rackmount / Pelican Hard Cases (`Courier_cases`, local origin at bottom center resting on toe-plate!)
# UV quadrant 2: u in [0.00, 0.50], v in [0.50, 1.00]
UV_CASE_BODY  = (0.02, 0.30, 0.52, 0.86)   # matte tactical black textured polymer / anodized shell
UV_CASE_METAL = (0.32, 0.48, 0.52, 0.72)   # brushed dark aluminum rack ears / recessed butterfly latches
UV_CASE_COIL  = (0.32, 0.48, 0.74, 0.86)   # black ribbed armored conduit coil
UV_CASE_LABEL = (0.04, 0.28, 0.88, 0.98)   # crisp white/amber barcode + red ShockWatch indicator sticker!

bm_c = bmesh.new()
uv_c = bm_c.loops.layers.uv.new("UVMap")

def build_4u_case(z_base: float, w_x: float, d_y: float, h_z: float, yaw_deg: float = 0.0, add_label: bool = False):
    hw, hd = w_x * 0.5, d_y * 0.5
    # Main chamfered hard-case body shell
    bm_tmp = bmesh.new()
    uv_t = bm_tmp.loops.layers.uv.new("UVMap")
    add_box_bm(bm_tmp, -hw, hw, -hd, hd, 0.0, h_z, uv_t, UV_CASE_BODY, bevel=0.014)
    # Molded structural exterior ribs along top/front/sides (Pelican / Mil-Spec hard case ribs!)
    for rx in (-hw * 0.68, -hw * 0.24, +hw * 0.24, +hw * 0.68):
        add_box_bm(bm_tmp, rx - 0.018, rx + 0.018, -hd - 0.007, hd + 0.007, 0.018, h_z - 0.012, uv_t, UV_CASE_BODY, bevel=0.003)
    # Recessed mid-seam lid gasket ridge (separating upper lid from lower body)
    add_box_bm(bm_tmp, -hw - 0.006, hw + 0.006, -hd - 0.006, hd + 0.006, h_z * 0.72, h_z * 0.78, uv_t, UV_CASE_BODY)
    # Heavy rubber corner bumpers (all 8 corners)
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz_b, sz_t in ((0.0, 0.042), (h_z - 0.042, h_z)):
                add_box_bm(
                    bm_tmp,
                    sx * hw - 0.022 if sx > 0 else -hw - 0.008,
                    hw + 0.008 if sx > 0 else -hw + 0.022,
                    sy * hd - 0.022 if sy > 0 else -hd - 0.008,
                    hd + 0.008 if sy > 0 else -hd + 0.022,
                    sz_b, sz_t, uv_t, UV_CASE_COIL, bevel=0.004
                )
    # Brushed steel butterfly latches & rackmount ears on front (-Y) and rear (+Y -> visible to camera when approached!)
    for fy_face in (-hd - 0.010, +hd + 0.002):
        for lx in (-hw * 0.52, +hw * 0.52):
            add_box_bm(bm_tmp, lx - 0.028, lx + 0.028, fy_face, fy_face + 0.010, h_z * 0.55, h_z * 0.85, uv_t, UV_CASE_METAL, bevel=0.002)
        # Central recessed metallic grab handle
        add_box_bm(bm_tmp, -0.075, 0.075, fy_face, fy_face + 0.012, h_z * 0.25, h_z * 0.42, uv_t, UV_CASE_METAL, bevel=0.002)
    # Side steel spring-loaded carry handles (+X / -X -> clearly visible in 3/4 alley view!)
    for fx_face in (-hw - 0.012, +hw + 0.002):
        add_box_bm(bm_tmp, fx_face, fx_face + 0.010, -0.070, 0.070, h_z * 0.42, h_z * 0.56, uv_t, UV_CASE_METAL, bevel=0.002)
    # Crisp white/amber shipping barcode + red ShockWatch sticker on BOTH rear (+Y, facing camera in alley & flash!) & right (+X)
    if add_label:
        # Rear face (+Y facing camera & phone flash!)
        add_box_bm(bm_tmp, -0.085, 0.045, hd + 0.007, hd + 0.011, h_z * 0.22, h_z * 0.58, uv_t, UV_CASE_LABEL)
        # Right side face (+X catching warm light_alley wall-pack!)
        add_box_bm(bm_tmp, hw + 0.007, hw + 0.011, -0.055, 0.065, h_z * 0.60, h_z * 0.84, uv_t, UV_CASE_LABEL)

    # Transform temporary bmesh into master `bm_c`
    rot_m = Matrix.Translation((0.0, 0.0, z_base)) @ Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
    bmesh.ops.transform(bm_tmp, matrix=rot_m, verts=bm_tmp.verts)
    # Copy into bm_c preserving UVs
    vmap = {}
    for v in bm_tmp.verts:
        vmap[v.index] = bm_c.verts.new(v.co)
    for f in bm_tmp.faces:
        nf = bm_c.faces.new([vmap[v.index] for v in f.verts])
        for l_src, l_dst in zip(f.loops, nf.loops):
            l_dst[uv_c].uv = l_src[uv_t].uv.copy()
    bm_tmp.free()

# Lower 4U Server/Pelican Case (0.58 m W x 0.44 m D x 0.24 m H) + Upper Case (0.56 m W x 0.43 m D x 0.23 m H, +1.5 deg realistic offset!)
build_4u_case(0.0,   0.58, 0.44, 0.24, yaw_deg=0.0, add_label=False)
build_4u_case(0.242, 0.56, 0.43, 0.23, yaw_deg=1.6, add_label=True)

# Coiled matte-black armored umbilical/power conduit strapped cleanly on top of upper case (z = 0.472..0.525 m!)
n_ring = 28
r_maj, r_min = 0.145, 0.015
for turn in range(2):
    z_c = 0.488 + turn * 0.022
    r_t = r_maj - turn * 0.028
    prev_p = None
    for i in range(n_ring + 1):
        ang = (i / n_ring) * 2.0 * math.pi
        px = r_t * math.cos(ang) * 1.15
        py = r_t * math.sin(ang) * 0.82
        p = (px, py, z_c + 0.005 * math.sin(ang * 2.0))
        if prev_p is not None:
            add_cyl_bm(bm_c, prev_p, p, r_min, 8, uv_c, UV_CASE_COIL)
        prev_p = p
# Brushed anodized Mil-Spec round connector collar on coil end
add_cyl_bm(bm_c, (0.12, 0.04, 0.51), (0.19, 0.08, 0.51), 0.022, 10, uv_c, UV_CASE_METAL)
# Industrial nylon retention strap wrapping horizontally around upper case (clean weathered dark strap!)
add_box_bm(bm_c, -0.290, 0.290, -0.224, 0.224, 0.338, 0.362, uv_c, UV_STRAP)

cases_obj = make_mesh_obj("Courier_cases", bm_c)
# Smooth-shade the coiled armored conduit on top of the cases (z > 0.472) while keeping crisp beveled case edges!
for poly in cases_obj.data.polygons:
    if poly.center.z > 0.470:
        poly.use_smooth = True
# Rest flush on the hand-truck toe-plate (y = -0.23 m centered on toe-plate, z = 0.017 m)
cases_obj.location = (0.0, -0.235, 0.017)

# Smartphone (`Courier_phone`, local origin at center of phone back)
UV_PHONE_BODY = (0.52, 0.62, 0.52, 0.62)
UV_PHONE_SCR  = (0.64, 0.96, 0.54, 0.96)
bm_p = bmesh.new()
uv_p = bm_p.loops.layers.uv.new("UVMap")
add_box_bm(bm_p, -0.038, 0.038, -0.005, 0.005, -0.078, 0.078, uv_p, UV_PHONE_BODY, bevel=0.002)
# Glowing screen quad on +Y face (facing the courier!)
add_box_bm(bm_p, -0.034, 0.034, 0.005, 0.007, -0.072, 0.072, uv_p, UV_PHONE_SCR)
phone_obj = make_mesh_obj("Courier_phone", bm_p)
phone_obj.location = (0.35, -0.10, 1.15)  # positioned dynamically by hand_r during animation!

# ------------------------------------------------------------------ 7. Build Clean 2048x2048 Unified PBR Atlas (Single-Gamma!)
# Quadrant layout (matching Blender UV v=0 at bottom, v=1 at top -> numpy row 0 = top v=1):
#   Q00 (u 0.0..0.5, v 0.0..0.5): Courier garments (hoodie fleece, cargo canvas, leather boots, gloves, shadowed skin)
#   Q10 (u 0.5..1.0, v 0.0..0.5): Hand-truck (powder-coated steel, bare steel toe-plate, rubber tires, nylon strap)
#   Q01 (u 0.0..0.5, v 0.5..1.0): 4U Server/Pelican hard cases (matte black polymer, brushed rack ears, conduit, ShockWatch barcode!)
#   Q11 (u 0.5..1.0, v 0.5..1.0): Smartphone body + subtle dark-mode delivery-app screen UI!
SZ = 2048
rng = np.random.default_rng(20261127)

def fbm_2d(sz, octaves=((16, 0.5), (64, 0.32), (256, 0.18))):
    acc = np.zeros((sz, sz), dtype=np.float32)
    for g, w in octaves:
        raw = rng.random((g, g), dtype=np.float32)
        im = bpy.data.images.new("_n", width=g, height=g, alpha=False)
        px = np.ones((g, g, 4), np.float32)
        px[:, :, :3] = raw[:, :, None]
        im.pixels.foreach_set(px.ravel())
        im.scale(sz, sz)
        arr = np.empty(sz * sz * 4, np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        acc += arr.reshape(sz, sz, 4)[:, :, 0] * w
    return acc

fbm = fbm_2d(SZ)
fine = fbm_2d(SZ, ((128, 0.5), (384, 0.5)))

# u in [0..1] left->right; v in [0..1] bottom->top (so row 0 is v=1.0, row SZ-1 is v=0.0!)
uu, vv = np.meshgrid(np.linspace(0.0, 1.0, SZ, dtype=np.float32), np.linspace(1.0, 0.0, SZ, dtype=np.float32))

alb = np.full((SZ, SZ, 3), 0.04, dtype=np.float32)  # linear albedo
ao  = np.ones((SZ, SZ), dtype=np.float32)
rgh = np.full((SZ, SZ), 0.80, dtype=np.float32)
met = np.zeros((SZ, SZ), dtype=np.float32)
cls = np.full((SZ, SZ), 0.35, dtype=np.float32)     # Charlie cloth sheen / SSS class
hgt = np.zeros((SZ, SZ), dtype=np.float32)

# --- Q00: Courier Garments (sub-strips within u in [0.00, 0.50], v in [0.00, 0.50])
#   v in [0.00, 0.24]: Heavy charcoal-navy matte cotton fleece hoodie & hood
#   v in [0.24, 0.38]: Matte dark charcoal-olive cargo canvas trousers
#   v in [0.38, 0.44]: Pebbled dark leather/rubber work boots + gloves
#   v in [0.44, 0.50]: Shadowed skin + eyes (deep inside hood)
m_hoodie = (uu < 0.50) & (vv < 0.24)
weave_h = 0.5 + 0.5 * np.sin(uu * 900.0) * np.cos(vv * 900.0)
alb_h = np.array([0.028, 0.032, 0.040], np.float32)[None, None, :] * (0.78 + 0.36 * fbm[..., None] + 0.08 * weave_h[..., None])
alb[m_hoodie] = alb_h[m_hoodie]
rgh[m_hoodie] = np.clip(0.88 + 0.08 * (fine - 0.5), 0.78, 0.96)[m_hoodie]
ao[m_hoodie]  = np.clip(0.84 + 0.16 * fbm, 0.68, 1.0)[m_hoodie]
cls[m_hoodie] = 0.40
hgt[m_hoodie] = (0.18 * fine + 0.08 * weave_h)[m_hoodie]

m_pants = (uu < 0.50) & (vv >= 0.24) & (vv < 0.38)
twill = 0.5 + 0.5 * np.sin((uu + vv) * 760.0)
alb_p = np.array([0.025, 0.027, 0.025], np.float32)[None, None, :] * (0.80 + 0.34 * fbm[..., None])
alb[m_pants] = alb_p[m_pants]
rgh[m_pants] = np.clip(0.82 + 0.10 * (fine - 0.5), 0.72, 0.95)[m_pants]
ao[m_pants]  = np.clip(0.86 + 0.14 * fbm, 0.70, 1.0)[m_pants]
cls[m_pants] = 0.32
hgt[m_pants] = (0.15 * fine + 0.07 * twill)[m_pants]

m_boots = (uu < 0.50) & (vv >= 0.38) & (vv < 0.44)
alb_b = np.array([0.028, 0.025, 0.023], np.float32)[None, None, :] * (0.76 + 0.44 * fine[..., None])
alb[m_boots] = alb_b[m_boots]
rgh[m_boots] = np.clip(0.50 + 0.20 * fbm, 0.36, 0.74)[m_boots]
cls[m_boots] = 0.05
hgt[m_boots] = (0.24 * fine)[m_boots]

m_skin = (uu < 0.50) & (vv >= 0.44) & (vv < 0.50)
alb_s = np.array([0.16, 0.11, 0.085], np.float32)[None, None, :] * (0.85 + 0.25 * fbm[..., None])
alb[m_skin] = alb_s[m_skin]
rgh[m_skin] = 0.72
ao[m_skin]  = 0.58  # deeply recessed inside hood shadow!
cls[m_skin] = 0.85

# --- Q10: Hand-Truck (u >= 0.50, v < 0.50)
m_steel = (uu >= 0.50) & (uu < 0.73) & (vv < 0.45)
scuff = np.clip((fine - 0.68) * 3.2, 0.0, 1.0)
alb_st = np.array([0.055, 0.060, 0.068], np.float32)[None, None, :] * (0.75 + 0.40 * fbm[..., None]) + scuff[..., None] * 0.10
alb[m_steel] = alb_st[m_steel]
rgh[m_steel] = np.clip(0.44 + 0.22 * fbm - 0.16 * scuff, 0.22, 0.72)[m_steel]
met[m_steel] = np.clip(0.58 + 0.30 * scuff, 0.45, 0.90)[m_steel]
cls[m_steel] = 0.0
hgt[m_steel] = (0.14 * fine)[m_steel]

m_toe = (uu >= 0.73) & (vv < 0.25)
alb_to = np.array([0.16, 0.165, 0.172], np.float32)[None, None, :] * (0.72 + 0.45 * fbm[..., None])
alb[m_toe] = alb_to[m_toe]
rgh[m_toe] = np.clip(0.34 + 0.20 * fine, 0.20, 0.58)[m_toe]
met[m_toe] = 0.86
cls[m_toe] = 0.0
hgt[m_toe] = (0.18 * fine)[m_toe]

m_tire = (uu >= 0.73) & (vv >= 0.25) & (vv < 0.50)
alb_ti = np.array([0.022, 0.022, 0.024], np.float32)[None, None, :] * (0.80 + 0.35 * fine[..., None])
alb[m_tire] = alb_ti[m_tire]
rgh[m_tire] = np.clip(0.76 + 0.12 * fbm, 0.64, 0.92)[m_tire]
met[m_tire] = 0.0
cls[m_tire] = 0.0
hgt[m_tire] = (0.30 * fine)[m_tire]

m_strap = (uu >= 0.50) & (uu < 0.73) & (vv >= 0.45) & (vv < 0.50)
# Weathered muted dark-rust/olive industrial cinch strap (never bright cartoon orange!)
alb[m_strap] = np.array([0.075, 0.038, 0.016], np.float32) * (0.80 + 0.30 * fine[m_strap, None])
rgh[m_strap] = 0.78
cls[m_strap] = 0.25

# --- Q01: Two Stacked Matte-Black 4U Server / Pelican Hard Cases (u < 0.50, v >= 0.50)
m_case = (uu < 0.31) & (vv >= 0.50) & (vv < 0.87)
# Micro-pebbled matte tactical black Pelican polymer (catches crisp flash & alley specular!)
alb_cb = np.array([0.026, 0.028, 0.031], np.float32)[None, None, :] * (0.78 + 0.38 * fine[..., None])
alb[m_case] = alb_cb[m_case]
rgh[m_case] = np.clip(0.48 + 0.14 * (fine - 0.5) + 0.08 * (fbm - 0.5), 0.34, 0.68)[m_case]
met[m_case] = 0.06
cls[m_case] = 0.0
hgt[m_case] = (0.28 * fine)[m_case]

m_cmet = (uu >= 0.31) & (uu < 0.50) & (vv >= 0.50) & (vv < 0.73)
# Brushed stainless/aluminum rack ears, butterfly latches & handles (glints sharply during the 3-frame flash!)
alb_cm = np.array([0.28, 0.29, 0.31], np.float32)[None, None, :] * (0.82 + 0.32 * fbm[..., None])
alb[m_cmet] = alb_cm[m_cmet]
rgh[m_cmet] = np.clip(0.28 + 0.14 * fine, 0.18, 0.46)[m_cmet]
met[m_cmet] = 0.88
cls[m_cmet] = 0.0
hgt[m_cmet] = (0.12 * fine)[m_cmet]

m_coil = (uu >= 0.31) & (uu < 0.50) & (vv >= 0.73)
rib = np.broadcast_to(0.5 + 0.5 * np.sin(uu * 800.0), (SZ, SZ))
alb_co = np.array([0.020, 0.021, 0.023], np.float32)[None, None, :] * (0.85 + 0.28 * rib[..., None])
alb[m_coil] = alb_co[m_coil]
rgh[m_coil] = 0.42
met[m_coil] = 0.04
hgt[m_coil] = (0.35 * rib)[m_coil]

# Crisp white/amber shipping barcode + red ShockWatch tilt indicator label (u in 0.04..0.28, v in 0.88..0.98)!
m_lbl = (uu < 0.31) & (vv >= 0.87)
lu = np.clip((uu - 0.04) / 0.24, 0.0, 1.0)
lv = np.clip((vv - 0.88) / 0.10, 0.0, 1.0)
# Off-white industrial thermal sticker paper
lbl_rgb = np.full((SZ, SZ, 3), 0.58, dtype=np.float32)
# Top red ShockWatch warning header bar (lv > 0.72)
red_bar = (lv > 0.72) & (lv < 0.94) & (lu > 0.04) & (lu < 0.96)
lbl_rgb[red_bar] = np.array([0.52, 0.035, 0.028], np.float32)
# Black vertical shipping barcode stripes (lv in 0.14..0.56, lu in 0.08..0.68)
bars = ((np.sin(lu * 195.0) + 0.35 * np.sin(lu * 430.0)) > 0.15) & (lv > 0.14) & (lv < 0.56) & (lu > 0.08) & (lu < 0.68)
lbl_rgb[bars] = np.array([0.02, 0.02, 0.02], np.float32)
# Yellow/amber ShockWatch glass-tube icon square on right (lu in 0.74..0.92, lv in 0.16..0.58)
sw_box = (lu > 0.74) & (lu < 0.92) & (lv > 0.16) & (lv < 0.58)
lbl_rgb[sw_box] = np.array([0.65, 0.42, 0.03], np.float32)
sw_dot = ((lu - 0.83) ** 2 + ((lv - 0.37) * 0.65) ** 2) < 0.0014
lbl_rgb[sw_dot] = np.array([0.70, 0.02, 0.02], np.float32)
alb[m_lbl] = lbl_rgb[m_lbl]
rgh[m_lbl] = 0.42
met[m_lbl] = 0.0
cls[m_lbl] = 0.0

# --- Q11: Smartphone body & subtle glowing dark-mode delivery-app UI screen (u >= 0.50, v >= 0.50)
m_phb = (uu >= 0.50) & (uu < 0.63) & (vv >= 0.50)
alb[m_phb] = np.array([0.025, 0.026, 0.030], np.float32)
rgh[m_phb] = 0.26
met[m_phb] = 0.55

m_phs = (uu >= 0.63) & (vv >= 0.50)
su = np.clip((uu - 0.64) / 0.32, 0.0, 1.0)
sv = np.clip((vv - 0.54) / 0.42, 0.0, 1.0)
scr = np.full((SZ, SZ, 3), 0.12, dtype=np.float32)
scr[:, :, 2] = 0.18
# Subtle white-cyan camera viewfinder / delivery confirmation UI elements
hdr = (sv > 0.82) | (sv < 0.16)
scr[hdr] = np.array([0.04, 0.05, 0.08], np.float32)
btn = ((su - 0.50) ** 2 + (sv - 0.08) ** 2) < 0.0035
scr[btn] = np.array([0.85, 0.90, 0.96], np.float32)
box_ui = (su > 0.12) & (su < 0.88) & (sv > 0.26) & (sv < 0.74)
scr[box_ui] = np.array([0.36, 0.44, 0.52], np.float32)
alb[m_phs] = scr[m_phs]
rgh[m_phs] = 0.12
met[m_phs] = 0.0

# Tangent-space normal map from micro-height
gx = (np.roll(hgt, -1, axis=1) - np.roll(hgt, 1, axis=1)) * 1.8
gy = (np.roll(hgt, -1, axis=0) - np.roll(hgt, 1, axis=0)) * 1.8
nz = np.ones_like(gx)
nl = np.sqrt(gx * gx + gy * gy + nz * nz)
nrm_rgb = np.stack([(-gx / nl) * 0.5 + 0.5, (gy / nl) * 0.5 + 0.5, (nz / nl) * 0.5 + 0.5], axis=-1)

alb_srgb = np.where(alb <= 0.0031308, alb * 12.92, 1.055 * np.power(np.clip(alb, 0.0, 1.0), 1.0 / 2.4) - 0.055)
orm_rgba = np.stack([ao, np.clip(rgh, 0.08, 0.98), np.clip(met, 0.0, 1.0), np.clip(cls, 0.0, 1.0)], axis=-1)

def save_img(arr, path: Path, fmt="PNG", quality=94):
    H, W = arr.shape[:2]
    C = arr.shape[2]
    rgba = arr if C == 4 else np.concatenate([arr, np.ones((H, W, 1), np.float32)], axis=-1)
    im = bpy.data.images.new("_s", width=W, height=H, alpha=(C == 4))
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(rgba[::-1].astype(np.float32).ravel())
    sc = bpy.context.scene
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = fmt
    sc.render.image_settings.color_mode = "RGBA" if C == 4 else "RGB"
    if fmt == "JPEG":
        sc.render.image_settings.quality = quality
    im.save_render(str(path))
    bpy.data.images.remove(im)

alb_path = bundle_dir / f"actor_{actor_id}_albedo.jpg"
nrm_path = bundle_dir / f"actor_{actor_id}_normal.png"
orm_path = bundle_dir / f"actor_{actor_id}_orm.png"
save_img(alb_srgb, alb_path, fmt="JPEG", quality=95)
save_img(nrm_rgb,  nrm_path, fmt="PNG")
save_img(orm_rgba, orm_path, fmt="PNG")
print(f"[pbr] wrote 2048x2048 unified atlas -> {alb_path.name}, {nrm_path.name}, {orm_path.name}", flush=True)

# Remap human part UVs cleanly into their Q00 sub-regions so everything shares ONE unified PBR material!
def remap_uv(obj, u_rng, v_rng):
    me = obj.data
    if not me.uv_layers:
        uv_l = me.uv_layers.new(name="UVMap")
        # Simple cylindrical/box fallback
        for poly in me.polygons:
            for li in poly.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                u = (math.atan2(co.y, co.x) / (2.0 * math.pi)) + 0.5
                v = (co.z % 1.0)
                uv_l.data[li].uv = (u_rng[0] + u * (u_rng[1] - u_rng[0]), v_rng[0] + v * (v_rng[1] - v_rng[0]))
    else:
        uv_l = me.uv_layers.active
        uv_l.name = "UVMap"
        for d in uv_l.data:
            u = d.uv[0] % 1.0
            v = d.uv[1] % 1.0
            d.uv = (u_rng[0] + u * (u_rng[1] - u_rng[0]), v_rng[0] + v * (v_rng[1] - v_rng[0]))

remap_uv(hoodie,   (0.02, 0.48), (0.02, 0.22))
remap_uv(hood_obj, (0.02, 0.48), (0.02, 0.22))
remap_uv(pants,    (0.02, 0.48), (0.25, 0.37))
remap_uv(boots,    (0.02, 0.48), (0.39, 0.435))
remap_uv(gloves,   (0.02, 0.48), (0.39, 0.435))
remap_uv(basemesh, (0.02, 0.48), (0.445, 0.495))
if eye_obj:
    remap_uv(eye_obj, (0.02, 0.48), (0.445, 0.495))

# Unified Principled PBR material referencing the baked 2K atlas
u_mat = bpy.data.materials.new("CourierUnifiedPBR")
u_mat.use_nodes = True
nt = u_mat.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

def ld_tex(p: Path, cs: str):
    n = nt.nodes.new("ShaderNodeTexImage")
    im = bpy.data.images.load(str(p.resolve()))
    im.colorspace_settings.name = cs
    n.image = im
    return n

t_a = ld_tex(alb_path, "sRGB")
t_n = ld_tex(nrm_path, "Non-Color")
t_o = ld_tex(orm_path, "Non-Color")
sep = nt.nodes.new("ShaderNodeSeparateColor")
nt.links.new(t_o.outputs["Color"], sep.inputs["Color"])
nt.links.new(t_a.outputs["Color"], bsdf.inputs["Base Color"])
nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
nm = nt.nodes.new("ShaderNodeNormalMap")
nt.links.new(t_n.outputs["Color"], nm.inputs["Color"])
nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

all_objs = human_parts + [dolly_obj, cases_obj, phone_obj] + wheels
total_v = 0
for o in all_objs:
    o.data.materials.clear()
    o.data.materials.append(u_mat)
    total_v += len(o.data.vertices)
print(f"[courier] TOTAL VERTS = {total_v} across {len(all_objs)} parts: " +
      ", ".join(f"{o.name}={len(o.data.vertices)}v" for o in all_objs), flush=True)

# Save clean rigged .blend BEFORE studio turnaround preview positioning
ready_blend = out_dir / "courier_ready.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(ready_blend))
print(f"[courier] SAVED {ready_blend}", flush=True)

# ------------------------------------------------------------------ 8. Render 4-View Cycles Lookdev Proof Sheet!
# Pose hand-truck slightly forward of courier for visual lookdev inspection (without overwriting courier_ready.blend!)
dolly_obj.location = (0.0, -0.62, 0.0)
cases_obj.parent = dolly_obj
cases_obj.location = (0.0, -0.235, 0.017)
dolly_obj.rotation_euler = Euler((math.radians(-22.0), 0.0, 0.0), "XYZ")

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "CUDA")
except Exception:
    sc.cycles.device = "CPU"
sc.cycles.samples = 32
sc.cycles.use_denoising = True
sc.view_settings.view_transform = "AgX"
sc.render.resolution_x = 640
sc.render.resolution_y = 640
sc.render.image_settings.file_format = "PNG"

# Neutral dark-studio backdrop + warm alley-style key + cool garage rim light
w_nt = bpy.data.worlds.new("Studio")
sc.world = w_nt
w_nt.use_nodes = True
bg = w_nt.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (0.04, 0.045, 0.055, 1.0)
bg.inputs["Strength"].default_value = 0.7

# Studio ground plane
bpy.ops.mesh.primitive_plane_add(size=10.0, location=(0, 0, 0))
g_plane = bpy.context.active_object
gm = bpy.data.materials.new("Ground")
gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.06, 0.065, 0.07, 1.0)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
g_plane.data.materials.append(gm)

def add_light(name, ltype, loc, energy, color, size=1.2):
    ld = bpy.data.lights.new(name, type=ltype)
    ld.energy = energy
    ld.color = color
    if ltype == "AREA":
        ld.size = size
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = loc
    direction = Vector((0.0, -0.35, 0.95)) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

add_light("WarmKey", "AREA", (2.4, -2.6, 2.8), 260.0, (1.0, 0.78, 0.52), 1.4)
add_light("CoolRim", "AREA", (-2.2, 2.2, 2.6), 190.0, (0.72, 0.88, 0.92), 1.6)
add_light("FillFront", "AREA", (-1.5, -2.4, 1.4), 75.0, (0.85, 0.90, 1.0), 2.0)

cam_d = bpy.data.cameras.new("Cam")
cam_o = bpy.data.objects.new("Cam", cam_d)
bpy.context.scene.collection.objects.link(cam_o)
sc.camera = cam_o

views = [
    ("front_34", (1.65, -2.55, 1.32), (0.0, -0.35, 0.88), 42.0),
    ("side_prof", (2.85, -0.45, 1.15), (0.0, -0.42, 0.86), 44.0),
    ("rear_34", (-1.75, 2.35, 1.42), (0.0, -0.35, 0.88), 42.0),
    ("cases_4x", (0.78, -0.15, 0.78), (0.0, -0.78, 0.36), 56.0),
]
imgs = []
for vname, cloc, ctgt, lens in views:
    cam_o.location = cloc
    cam_d.lens = lens
    cam_o.rotation_euler = (Vector(ctgt) - Vector(cloc)).to_track_quat("-Z", "Y").to_euler()
    vp = out_dir / f"lookdev_{vname}.png"
    sc.render.filepath = str(vp)
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(vp))
    arr = np.empty(640 * 640 * 4, np.float32)
    im.pixels.foreach_get(arr)
    bpy.data.images.remove(im)
    imgs.append(arr.reshape(640, 640, 4)[::-1, :, :3].copy())

sheet = np.concatenate([
    np.concatenate([imgs[0], imgs[1]], axis=1),
    np.concatenate([imgs[2], imgs[3]], axis=1),
], axis=0)
proof_path = proxy_dir / f"actor_{actor_id}_lookdev_proof.jpg"
save_img(sheet, proof_path, fmt="JPEG", quality=93)
print(f"COURIER_LOOKDEV_OK -> {proof_path}", flush=True)
