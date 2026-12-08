"""PBR-proofed 2K texture baker for generative 3D characters (Hunyuan3D-2.1 / TRELLIS.2).

Bakes in Blender 5.2 Cycles (GPU) onto the character's UV atlas:
  1. High-to-low tangent-space normal map (from high-res shape mesh + subtle fabric weave micro-relief)
  2. Raytraced Cycles Ambient Occlusion (64 samples, 0.35 m cavity radius)
  3. PBR-audited Roughness, Metallic (eliminating dielectric metallic bias!), and Material Class (Cloth Sheen / Skin SSS)
  4. Packs WebGPU ACT2 textures:
       bundle/actor_<id>_albedo.jpg
       bundle/actor_<id>_normal.png
       bundle/actor_<id>_orm.png   (R=AO, G=Roughness, B=Metallic, A=Sheen/SSS class)
  5. Writes visual PBR buffer inspection sheet proxy/actor_<id>_pbr_audit.jpg

Run (Blender):
  CUDA_VISIBLE_DEVICES=0 blender/run -b --factory-startup -P harness/stages/character_pbr_bake.py -- <scene_dir> <actor_id> <src_dir>
"""
import bpy
import math, os, sys
from pathlib import Path
from mathutils import Vector
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0])
actor_id = argv[1]
src_dir = Path(argv[2])
bundle = sd / "bundle"
proxy = sd / "proxy"
bundle.mkdir(parents=True, exist_ok=True)
proxy.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.cycles.samples = 64
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 2
scene.render.bake.margin = 16
scene.render.bake.use_clear = True

# 1. Load metric PBR mesh (low/mid-poly with UVs from PaintPBR)
bpy.ops.import_scene.gltf(filepath=str(src_dir / "aunt_pbr_metric.glb"))
low = [o for o in scene.objects if o.type == "MESH"][0]
low.name = "ActorLow"
bpy.context.view_layer.objects.active = low
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
bpy.ops.object.shade_smooth()

# 2. Load high-res sculpted shape mesh and align its bounding box identically to ActorLow for H2L normal bake
bpy.ops.import_scene.gltf(filepath=str(src_dir / "aunt_shape.glb"))
high = [o for o in scene.objects if o.type == "MESH" and o != low][0]
high.name = "ActorHigh"
bpy.context.view_layer.objects.active = high
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

def bbox_minmax(obj):
    bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    mn = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
    mx = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
    return mn, mx

mnL, mxL = bbox_minmax(low)
mnH, mxH = bbox_minmax(high)
ctrL, szL = (mnL + mxL) * 0.5, (mxL - mnL)
ctrH, szH = (mnH + mxH) * 0.5, (mxH - mnH)
scH = Vector((szL.x / max(szH.x, 1e-4), szL.y / max(szH.y, 1e-4), szL.z / max(szH.z, 1e-4)))
for v in high.data.vertices:
    v.co.x = (v.co.x - ctrH.x) * scH.x + ctrL.x
    v.co.y = (v.co.y - ctrH.y) * scH.y + ctrL.y
    v.co.z = (v.co.z - ctrH.z) * scH.z + ctrL.z
high.data.update()
bpy.ops.object.shade_smooth()

# 3. Create bake target material on ActorLow
mat = bpy.data.materials.new("BakeMat")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])

SZ = 2048
img_ao = bpy.data.images.new("BakeAO", width=SZ, height=SZ, alpha=False)
img_ao.colorspace_settings.name = "Non-Color"
img_nrm = bpy.data.images.new("BakeNrm", width=SZ, height=SZ, alpha=False)
img_nrm.colorspace_settings.name = "Non-Color"
img_pos = bpy.data.images.new("BakePos", width=SZ, height=SZ, alpha=False, float_buffer=True)
img_pos.colorspace_settings.name = "Non-Color"

tex_node = nt.nodes.new("ShaderNodeTexImage")
low.data.materials.clear()
low.data.materials.append(mat)

# 3a. Bake Raytraced Ambient Occlusion (AO node -> Emission for exact distance control!)
ao_node = nt.nodes.new("ShaderNodeAmbientOcclusion")
ao_node.samples = 32
ao_node.inputs["Distance"].default_value = 0.32
em_node = nt.nodes.new("ShaderNodeEmission")
nt.links.new(ao_node.outputs["AO"], em_node.inputs["Color"])
nt.links.new(em_node.outputs["Emission"], out_n.inputs["Surface"])

high.hide_render = True
high.hide_viewport = True
bpy.ops.object.select_all(action="DESELECT")
low.select_set(True)
bpy.context.view_layer.objects.active = low
tex_node.image = img_ao
nt.nodes.active = tex_node
scene.render.bake.use_selected_to_active = False
bpy.ops.object.bake(type="EMIT")
print("BAKE_AO_OK", flush=True)

# 3b. Bake Object-Space Position (so we know exact 3D height/region of every UV texel: head/face vs coat vs hands vs boots!)
geom_node = nt.nodes.new("ShaderNodeNewGeometry")
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
comb = nt.nodes.new("ShaderNodeCombineXYZ")
# Map X in [-0.6, 0.6] -> [0,1], Y in [-0.3, 0.3] -> [0,1], Z in [0, 1.7] -> [0,1]
nt.links.new(geom_node.outputs["Position"], sep.inputs["Vector"])
for ch, mn_v, sp_v in [("X", -0.6, 1.2), ("Y", -0.3, 0.6), ("Z", 0.0, 1.7)]:
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = mn_v
    mr.inputs["From Max"].default_value = mn_v + sp_v
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs[ch], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], comb.inputs[ch])
nt.links.new(comb.outputs["Vector"], em_node.inputs["Color"])
tex_node.image = img_pos
nt.nodes.active = tex_node
scene.cycles.samples = 4
bpy.ops.object.bake(type="EMIT")
print("BAKE_POS_OK", flush=True)

# 3c. Bake High-to-Low Tangent-Space Normal Map (aunt_shape.glb 117k faces -> ActorLow 40k faces)
high.hide_render = False
high.hide_viewport = False
nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
bpy.ops.object.select_all(action="DESELECT")
high.select_set(True)
low.select_set(True)
bpy.context.view_layer.objects.active = low
tex_node.image = img_nrm
nt.nodes.active = tex_node
scene.cycles.samples = 16
scene.render.bake.use_selected_to_active = True
scene.render.bake.cage_extrusion = 0.008
scene.render.bake.max_ray_distance = 0.025
scene.render.bake.normal_space = "TANGENT"
bpy.ops.object.bake(type="NORMAL")
print("BAKE_NORMAL_OK", flush=True)

# 4. Pull pixels into numpy for PBR auditing, micro-weave normal synthesis, and packing
def img_to_np(im):
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    # Blender stores bottom-to-top; flip Y to standard top-to-bottom image convention
    return a.reshape(h, w, 4)[::-1].copy()

def load_img_np(path, cs="Non-Color"):
    im = bpy.data.images.load(str(path))
    im.colorspace_settings.name = cs
    arr = img_to_np(im)
    bpy.data.images.remove(im)
    return arr

alb_srgb = load_img_np(src_dir / "aunt_pbr.jpg", "Non-Color")[..., :3]
rgh_raw  = load_img_np(src_dir / "aunt_pbr_roughness.jpg", "Non-Color")[..., 0]
met_raw  = load_img_np(src_dir / "aunt_pbr_metallic.jpg", "Non-Color")[..., 0]
ao_raw   = img_to_np(img_ao)[..., 0]
nrm_h2l  = img_to_np(img_nrm)[..., :3]
pos_enc  = img_to_np(img_pos)[..., :3]

# Decode 3D coordinates per texel
px = pos_enc[..., 0] * 1.2 - 0.6
py = pos_enc[..., 1] * 0.6 - 0.3
pz = pos_enc[..., 2] * 1.7

# Region classification per UV texel (combining 3D height + photographic hue/saturation — sign-agnostic on Y!)
r, g, b = alb_srgb[..., 0], alb_srgb[..., 1], alb_srgb[..., 2]
luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
rg_warm = (r - b)
# Skin detection: warm peach/tan albedo in face height (z > 1.30) OR hand height (|x| > 0.24, 0.55 < z < 1.05)
is_face_zone = (pz > 1.30) & (pz < 1.62) & (np.abs(px) < 0.14)
is_hand_zone = (np.abs(px) > 0.24) & (pz > 0.52) & (pz < 1.05)
skin_hue = (r > 0.36) & (g > 0.20) & (r > g * 1.06) & (g > b * 1.05) & (rg_warm > 0.09)
# Also catch any bright warm peach skin anywhere (robust even if pos_enc slightly clipped)
skin_mask = (((is_face_zone | is_hand_zone) & skin_hue) | ((r > 0.52) & (g > 0.34) & (b > 0.22) & (r > g * 1.12) & (g > b * 1.08) & (pz > 0.50))).astype(np.float32)
# Boots region: z < 0.23
boot_mask = (pz < 0.235).astype(np.float32)
# Shawl / headscarf region: burgundy-plum hue (r significantly > g and r > b) in upper body (z > 1.02)
shawl_mask = ((pz > 1.02) & (r > g * 1.35) & (r > 0.10) & (skin_mask < 0.5)).astype(np.float32)
# Coat / skirt wool cloth: everything else above boots & not skin
cloth_mask = np.clip(1.0 - skin_mask - boot_mask, 0.0, 1.0)

# Smoothstep helper
def sstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)

# 4a. PBR-proofed Metallic: eliminate the ~0.14 dielectric bias across wool/shawl/skin!
# Only genuinely metallic button trims (raw metallic > 0.34, localized on front coat) survive.
met_clean = sstep(0.34, 0.58, met_raw) * (1.0 - skin_mask) * (1.0 - shawl_mask) * (1.0 - boot_mask)

# 4b. PBR-proofed Roughness:
#   - Skin: natural matte weathered skin (0.64..0.76) — kills plastic waxy specular!
#   - Wool coat & knitted shawl: heavy matte winter fabric (0.82..0.95)
#   - Leather winter boots: worn waxed leather (0.36..0.54) — catches subtle headlight/snow glints!
#   - Buttons (where met_clean > 0.2): semi-glossy horn/brass (0.28..0.42)
rgh_cloth = np.clip(0.78 + 0.22 * rgh_raw, 0.80, 0.96)
rgh_skin  = np.clip(0.58 + 0.24 * rgh_raw, 0.64, 0.78)
rgh_boot  = np.clip(0.32 + 0.28 * rgh_raw, 0.35, 0.56)
rgh_clean = cloth_mask * rgh_cloth + skin_mask * rgh_skin + boot_mask * rgh_boot
rgh_clean = rgh_clean * (1.0 - met_clean) + np.clip(rgh_raw, 0.25, 0.42) * met_clean

# 4c. Material class mask (ORM.a):
#   - Cloth wool / shawl: 0.34..0.44 (Charlie fabric sheen intensity!)
#   - Skin: 0.85 (Wrapped SSS mask!)
#   - Boots: 0.04 (pure dielectric GGX)
mat_class = cloth_mask * (0.34 + 0.10 * shawl_mask) + skin_mask * 0.85 + boot_mask * 0.04
mat_class = np.clip(mat_class, 0.0, 1.0)

# 4d. Cycles AO: mild realistic contrast curve (keep cavities natural, never black holes)
ao_clean = np.clip(0.28 + 0.72 * np.power(np.clip(ao_raw, 0.0, 1.0), 0.85), 0.22, 1.0)

# 4e. Tangent-space Normal Map: combine H2L sculpted normal with crisp micro-weave / knit relief from albedo luma!
# High-pass Sobel on luma captures herringbone wool weave, knit ribs, button edges, and boot stitching.
gy, gx = np.gradient(luma)
# Mask micro-bump: strong on wool/shawl/boots, very gentle on skin
bump_gain = cloth_mask * (1.8 + 0.9 * shawl_mask) + boot_mask * 1.4 + skin_mask * 0.45
n_h2l = nrm_h2l * 2.0 - 1.0
# Where H2L bake missed or hit a backside (z < 0.65), default to flat tangent normal (0, 0, 1) — zero green/red flip artifacts!
n_len = np.linalg.norm(n_h2l, axis=-1, keepdims=True)
n_unit = n_h2l / np.maximum(n_len, 1e-5)
good_h2l = (n_len[..., 0] > 0.3) & (n_unit[..., 2] > 0.65)
n_h2l = np.where(good_h2l[..., None], n_unit, np.array([0.0, 0.0, 1.0], np.float32))
# Blend Reoriented Normal Mapping (RNM-style tangent perturbation)
nx = n_h2l[..., 0] - gx * bump_gain * 2.2
ny = n_h2l[..., 1] + gy * bump_gain * 2.2
nz = np.maximum(n_h2l[..., 2], 0.25)
inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
nrm_out = np.stack([nx * inv_n * 0.5 + 0.5, ny * inv_n * 0.5 + 0.5, nz * inv_n * 0.5 + 0.5], axis=-1)
nrm_out = np.clip(nrm_out, 0.0, 1.0)

# 4f. Albedo calibration: keep dark charcoal wool authentically dark & matte (never chalky), slight gentle de-light
alb_out = np.clip(alb_srgb, 0.0, 1.0)
# Gently darken coat wool ~8% so it absorbs light naturally in the snowy dusk street as requested
coat_only = cloth_mask * (1.0 - shawl_mask)
alb_out = alb_out * (1.0 - 0.10 * coat_only[..., None])

def save_np_img(arr_hwc, path, fmt="PNG", quality=94):
    h, w = arr_hwc.shape[:2]
    if arr_hwc.shape[-1] == 3:
        rgba = np.concatenate([arr_hwc, np.ones((h, w, 1), np.float32)], axis=-1)
    else:
        rgba = arr_hwc
    im = bpy.data.images.new("TmpSave", width=w, height=h, alpha=(arr_hwc.shape[-1] == 4))
    im.colorspace_settings.name = "Non-Color"
    # Flip back to Blender bottom-to-top
    im.pixels.foreach_set(rgba[::-1].astype(np.float32).ravel())
    scene.render.image_settings.file_format = fmt
    scene.render.image_settings.color_mode = "RGBA" if arr_hwc.shape[-1] == 4 else "RGB"
    if fmt == "JPEG":
        scene.render.image_settings.quality = quality
    im.save_render(str(path))
    bpy.data.images.remove(im)

# Wait: save_render applies view_transform unless color_management is Raw! Set view_transform=Raw during saves!
scene.view_settings.view_transform = "Raw"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0

p_alb = bundle / f"actor_{actor_id}_albedo.jpg"
p_nrm = bundle / f"actor_{actor_id}_normal.png"
p_orm = bundle / f"actor_{actor_id}_orm.png"
orm_rgba = np.stack([ao_clean, rgh_clean, met_clean, mat_class], axis=-1)

save_np_img(alb_out, p_alb, fmt="JPEG", quality=95)
save_np_img(nrm_out, p_nrm, fmt="PNG")
save_np_img(orm_rgba, p_orm, fmt="PNG")

print(f"PBR_AUDIT albedo med={np.median(alb_out):.3f} ao med={np.median(ao_clean):.3f} rough med={np.median(rgh_clean):.3f} (skin={rgh_clean[skin_mask>0.5].mean() if (skin_mask>0.5).any() else 0:.2f}, boot={rgh_clean[boot_mask>0.5].mean() if (boot_mask>0.5).any() else 0:.2f}) metal_p99={np.percentile(met_clean, 99):.3f} skin_px={int((skin_mask>0.5).sum())}", flush=True)

# 5. Build visual PBR buffer audit sheet (Albedo | Normal | AO | Roughness | Metallic | MatClass) at 512 each
def ds(a, s=4):
    a3 = a if a.ndim == 3 else np.repeat(a[..., None], 3, axis=-1)
    h, w, c = a3.shape
    return a3[:h - h % s, :w - w % s].reshape(h // s, s, w // s, s, c).mean(axis=(1, 3))

row1 = np.concatenate([ds(alb_out, 4), ds(nrm_out, 4), ds(ao_clean, 4)], axis=1)
row2 = np.concatenate([ds(rgh_clean, 4), ds(met_clean, 4), ds(mat_class, 4)], axis=1)
audit = np.concatenate([row1, row2], axis=0)
save_np_img(audit, proxy / f"actor_{actor_id}_pbr_audit.jpg", fmt="JPEG", quality=92)
print("PBR_BAKE_DONE", flush=True)
