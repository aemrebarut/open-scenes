"""Standard botany light stage (Blender 5.2 Cycles, OptiX on the worker; run by botany_experiment_runner.py).

  blender/run -b --factory-startup -P harness/stages/botany_lightstage.py -- <exp_dir> <job.json>

Opens <exp_dir>/work/asset.blend and renders, at the same framing for every candidate (Standard view transform,
no denoiser, so judges see raw samples):
  overcast.png        bright overcast sky (the upper half of the plant stands against it: halo / fringe test)
  porch.png           2700 K porch lamp, 6 cm bulb, night sky
  headlight.png       two 4500 K LED headlamps 1.5 m apart at 0.65 m, grazing (wet)
  headlight_dry.png   same with the water film removed (wet/dry specular ratio)
  backlight.png       5200 K sun 15 deg above the horizon behind the plant, dim sky (chlorophyll transmission)
  macro.png           100 mm lens on the densest leaf region, overcast (1:1 micro-detail)
  silhouette.png      coverage alpha (transparent film), monochrome
  classes.png         flat class IDs: leaf red, stem green, wood blue, moss yellow (1 sample, box filter)
  dark.png            every light and the sky off (anything visible here is emission)
  shadow_gt.png       top-down orthographic white receiver under a vertical 0.53 deg sun, plant invisible to camera;
  shadow_ref.png      the same without the plant -> T = shadow_gt / shadow_ref (Cycles transmittance incl. leaf transmission)
  deep_shadow.npz     the same light rays traced through the geometry: every hit (depth along the ray, coverage c,
                      transmittance t rgb), up to 128 per ray (sorted per-ray reference for the four-bin estimator)
  scene_stats.json    triangles, bounds, material audit (image alpha cut-outs, procedural-noise masks, emission)
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
EXP = Path(argv[0]).resolve()
JOB = json.loads(Path(argv[1]).read_text())
S = JOB.get("stage", {})
RES = int(S.get("res", 768)); SPP = int(S.get("samples", 128)); MACRO_RES = int(S.get("macro_res", RES))
ONLY = set(S.get("only", []))


def kelvin_rgb(K):
    """Planckian locus to linear Rec.709 (Kang et al. 2002 xy, normalised to max 1)."""
    T = float(K)
    x = (-0.2661239e9 / T ** 3 - 0.2343589e6 / T ** 2 + 0.8776956e3 / T + 0.179910) if T <= 4000 else \
        (-3.0258469e9 / T ** 3 + 2.1070379e6 / T ** 2 + 0.2226347e3 / T + 0.240390)
    y = (-1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683) if T <= 2222 else \
        (-0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867) if T <= 4000 else \
        (3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483)
    X, Y, Z = x / y, 1.0, (1 - x - y) / y
    rgb = np.array([3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z, -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
                    0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z])
    rgb = np.clip(rgb, 0, None)
    return tuple((rgb / rgb.max()).tolist())


def setup_cycles(sc, samples, res_x, res_y):
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    dev = "CPU"
    for t in ("OPTIX", "CUDA", "METAL"):
        try:
            prefs.compute_device_type = t; prefs.get_devices()
            if any(d.type == t for d in prefs.devices):
                for d in prefs.devices: d.use = d.type == t
                dev = "GPU"; break
        except TypeError:
            continue
    sc.cycles.device = dev
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.005
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 8; sc.cycles.transmission_bounces = 8; sc.cycles.transparent_max_bounces = 64
    sc.cycles.diffuse_bounces = 3; sc.cycles.glossy_bounces = 3
    sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"; sc.cycles.filter_width = 1.5
    sc.render.resolution_x, sc.render.resolution_y = res_x, res_y
    sc.render.resolution_percentage = 100
    sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0; sc.view_settings.gamma = 1.0
    sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_depth = "16"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.film_transparent = False
    return dev


def world(sc, zenith, horizon, ground, strength=1.0):
    w = sc.world or bpy.data.worlds.new("W"); sc.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld"); bg = nt.nodes.new("ShaderNodeBackground")
    tc = nt.nodes.new("ShaderNodeTexCoord"); sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    # world Generated = ray direction; its z (-1..1) mapped to 0..1 drives ground -> horizon -> zenith
    ma = nt.nodes.new("ShaderNodeMath"); ma.operation = "MULTIPLY_ADD"; ma.inputs[1].default_value = 0.5; ma.inputs[2].default_value = 0.5
    nt.links.new(sep.outputs["Z"], ma.inputs[0]); nt.links.new(ma.outputs[0], ramp.inputs["Fac"])
    cr = ramp.color_ramp
    cr.elements[0].position = 0.48; cr.elements[0].color = (*ground, 1)
    cr.elements[1].position = 1.0; cr.elements[1].color = (*zenith, 1)
    e = cr.elements.new(0.52); e.color = (*horizon, 1)
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"]); bg.inputs["Strength"].default_value = strength
    nt.links.new(bg.outputs[0], out.inputs[0])


def clear_lights():
    for o in list(bpy.data.objects):
        if o.type == "LIGHT": bpy.data.objects.remove(o, do_unlink=True)


def add_light(kind, loc, energy, color, size=0.05, target=None, spot=None, angle=None):
    ld = bpy.data.lights.new(kind, kind); ld.energy = energy; ld.color = color
    if kind in ("POINT", "SPOT"): ld.shadow_soft_size = size
    if kind == "SPOT": ld.spot_size = spot[0]; ld.spot_blend = spot[1]
    if kind == "SUN": ld.angle = angle
    o = bpy.data.objects.new(kind, ld); o.location = loc; bpy.context.scene.collection.objects.link(o)
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


def set_wet(on):
    for m in bpy.data.materials:
        if not m.use_nodes: continue
        for n in m.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                if "_wet0" not in m: m["_wet0"] = n.inputs["Coat Weight"].default_value
                n.inputs["Coat Weight"].default_value = m["_wet0"] if on else 0.0


def render(sc, cam, path, transparent=False):
    sc.camera = cam; sc.render.film_transparent = transparent
    sc.render.image_settings.color_mode = "RGBA" if transparent else "RGB"
    sc.render.filepath = str(path)
    t = time.time(); bpy.ops.render.render(write_still=True)
    return round(time.time() - t, 2)


def material_audit():
    out = []
    for m in bpy.data.materials:
        if not m.use_nodes or m.users == 0: continue
        nodes = m.node_tree.nodes; links = m.node_tree.links
        types = sorted({n.bl_idname for n in nodes})
        alpha_from_image = any(l.to_socket.name == "Alpha" and l.from_node.bl_idname == "ShaderNodeTexImage" for l in links)
        noise_to_alpha = any(l.to_socket.name in ("Alpha", "Fac") and l.from_node.bl_idname in ("ShaderNodeTexNoise", "ShaderNodeTexMusgrave", "ShaderNodeTexVoronoi") for l in links)
        emission = 0.0
        for n in nodes:
            if n.type == "BSDF_PRINCIPLED":
                c = n.inputs["Emission Color"].default_value; emission = max(emission, n.inputs["Emission Strength"].default_value * max(c[0], c[1], c[2]))
            if n.type == "EMISSION": emission = max(emission, n.inputs["Strength"].default_value)
        cut_cov = None
        if alpha_from_image:
            img = next(n.image for n in nodes if n.bl_idname == "ShaderNodeTexImage" and n.image)
            px = np.array(img.pixels[:]).reshape(-1, 4)
            cut_cov = round(float((px[:, 3] > 0.5).mean()), 4)
            fringe = px[(px[:, 3] < 0.1)][:, :3]
            fringe_rgb = fringe.mean(0).round(3).tolist() if len(fringe) else None
        else:
            fringe_rgb = None
        out.append({"name": m.name, "class": m.get("botany_class"), "node_types": types, "alpha_from_image": alpha_from_image,
                     "image_alpha_coverage": cut_cov, "transparent_texel_rgb": fringe_rgb, "noise_driven_mask": noise_to_alpha,
                     "emission": round(float(emission), 5), "proxy": m.get("botany_proxy"),
                     "trans": list(m.get("botany_trans", [])), "users": m.users})
    return out


def world_verts(o, max_n=None):
    n = len(o.data.vertices); co = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    if max_n and n > max_n: co = co[:: n // max_n]
    M = np.array(o.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def mesh_objects():
    return [o for o in bpy.data.objects if o.type == "MESH" and not o.name.startswith("_stage")]


def deep_shadow(objs, bounds, n=128, max_hits=128):
    """Sorted per-ray hits along vertical light rays (top-down), with coverage from image alpha where a cut-out drives it."""
    dg = bpy.context.evaluated_depsgraph_get()
    lo, hi = bounds
    trees, info = [], []
    for o in objs:
        oe = o.evaluated_get(dg); me = oe.to_mesh(); me.calc_loop_triangles()
        mw = o.matrix_world
        verts = [mw @ v.co for v in me.vertices]
        polys = [tuple(t.vertices) for t in me.loop_triangles]
        uvs = None
        if me.uv_layers.active:
            uvl = me.uv_layers.active.data
            uvs = [[tuple(uvl[li].uv) for li in t.loops] for t in me.loop_triangles]
        mat_idx = [t.material_index for t in me.loop_triangles]
        mats = [m for m in o.data.materials]
        imgs = []
        for m in mats:
            arr = None
            if m and m.use_nodes and any(l.to_socket.name == "Alpha" and l.from_node.bl_idname == "ShaderNodeTexImage" for l in m.node_tree.links):
                img = next(nn.image for nn in m.node_tree.nodes if nn.bl_idname == "ShaderNodeTexImage" and nn.image)
                arr = np.array(img.pixels[:], np.float32).reshape(img.size[1], img.size[0], 4)[..., 3]
            trans = list(m.get("botany_trans", [0, 0, 0])) if m else [0, 0, 0]
            imgs.append((arr, trans))
        trees.append(BVHTree.FromPolygons(verts, polys)); info.append((verts, polys, uvs, mat_idx, imgs))
        oe.to_mesh_clear()
    xs = np.linspace(lo[0], hi[0], n); ys = np.linspace(lo[1], hi[1], n)
    top = hi[2] + 0.05
    hits = np.zeros((n, n, max_hits, 5), np.float32); cnt = np.zeros((n, n), np.int32)
    down = Vector((0, 0, -1))
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            hl = []
            for ti, tree in enumerate(trees):
                o = Vector((x, y, top)); travelled = 0.0
                for _ in range(max_hits):
                    loc, nrm, fi, dist = tree.ray_cast(o, down)
                    if loc is None: break
                    travelled += dist
                    verts, polys, uvs, mat_idx, imgs = info[ti]
                    arr, trans = imgs[mat_idx[fi]] if mat_idx[fi] < len(imgs) else (None, [0, 0, 0])
                    c = 1.0
                    if arr is not None and uvs is not None:
                        a, b, cc = (verts[k] for k in polys[fi])
                        v0, v1, v2 = b - a, cc - a, loc - a
                        d00, d01, d11, d20, d21 = v0.dot(v0), v0.dot(v1), v1.dot(v1), v2.dot(v0), v2.dot(v1)
                        den = d00 * d11 - d01 * d01 or 1e-12
                        wb = (d11 * d20 - d01 * d21) / den; wc = (d00 * d21 - d01 * d20) / den; wa = 1 - wb - wc
                        uv = [wa * uvs[fi][0][k] + wb * uvs[fi][1][k] + wc * uvs[fi][2][k] for k in range(2)]
                        h, w = arr.shape
                        c = float(arr[min(h - 1, max(0, int(uv[1] * h))), min(w - 1, max(0, int(uv[0] * w)))])
                    if c > 0.004: hl.append((top - loc.z, c, *trans))
                    o = loc + down * 1e-4; travelled += 1e-4
            hl.sort()
            k = min(len(hl), max_hits); cnt[iy, ix] = k
            if k: hits[iy, ix, :k] = np.array(hl[:k], np.float32)
    return {"hits": hits, "count": cnt, "x": xs.astype(np.float32), "y": ys.astype(np.float32), "top_z": np.float32(top),
            "ground_depth": np.float32(top - lo[2] + 0.0)}


def main():
    t0 = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(EXP / "work/asset.blend"))
    sc = bpy.context.scene
    dev = setup_cycles(sc, SPP, RES, RES)
    objs = mesh_objects()
    pts = np.concatenate([world_verts(o, 3000) for o in objs])
    lo, hi = pts.min(0), pts.max(0)
    ctr = (lo + hi) / 2; size = float(np.linalg.norm(hi - lo))
    tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs)
    # ground: dark wet soil disc
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=max(size * 2, 1.5), fill_type="NGON", location=(ctr[0], ctr[1], lo[2] - 0.002))
    ground = bpy.context.active_object; ground.name = "_stage_ground"
    gm = bpy.data.materials.new("_stage_soil"); gm.use_nodes = True
    gb = gm.node_tree.nodes["Principled BSDF"]; gb.inputs["Base Color"].default_value = (0.045, 0.038, 0.03, 1); gb.inputs["Roughness"].default_value = 0.75
    ground.data.materials.append(gm)
    # main camera: 3/4 view looking down 30 deg, like the locked plate camera on the ground flora
    cd = bpy.data.cameras.new("_stage_cam"); cd.lens = 50; cd.sensor_width = 36
    cam = bpy.data.objects.new("_stage_cam", cd); sc.collection.objects.link(cam)
    dist = size * 1.45 + 0.4
    look = Vector((ctr[0], ctr[1], lo[2] + (hi[2] - lo[2]) * 0.45))
    el = math.radians(float(S.get("elevation_deg", 30)))
    cam.location = look + Vector((-0.55 * math.cos(el), -0.83 * math.cos(el), math.sin(el))) * dist
    cam.rotation_euler = (look - cam.location).to_track_quat("-Z", "Y").to_euler()
    # skyline camera: 4 deg elevation, the plant against the bright overcast sky (halo / fringe / stair-step test)
    kd = bpy.data.cameras.new("_stage_sky"); kd.lens = 50; kd.sensor_width = 36
    kcam = bpy.data.objects.new("_stage_sky", kd); sc.collection.objects.link(kcam)
    kcam.location = Vector((ctr[0] - dist * 0.55, ctr[1] - dist * 0.83, lo[2] + 0.04 + (hi[2] - lo[2]) * 0.15))
    kcam.rotation_euler = (look - kcam.location).to_track_quat("-Z", "Y").to_euler()
    # macro: 100 mm on the densest leaf point (most leaf vertices within 5 cm)
    leaf = [o for o in objs if any(m and m.get("botany_class") in ("leaf", "moss") for m in o.data.materials)] or objs
    lp = np.concatenate([world_verts(o, 4000) for o in leaf])
    sel = lp[np.random.default_rng(0).choice(len(lp), min(600, len(lp)), replace=False)]
    dens = [(np.linalg.norm(lp - p, axis=1) < 0.05).sum() - 0.5 * abs(p[2] - (lo[2] + hi[2]) / 2) for p in sel]
    focus = Vector(sel[int(np.argmax(dens))])
    md = bpy.data.cameras.new("_stage_macro"); md.lens = 100; md.sensor_width = 36
    mcam = bpy.data.objects.new("_stage_macro", md); sc.collection.objects.link(mcam)
    dirv = (cam.location - focus).normalized()
    mcam.location = focus + dirv * 0.42
    mcam.rotation_euler = (focus - mcam.location).to_track_quat("-Z", "Y").to_euler()
    md.dof.use_dof = False

    timings = {}
    rig = {"overcast": dict(sky=((0.95, 1.0, 1.08), (0.85, 0.88, 0.9), (0.12, 0.12, 0.1)), lights=[]),
           "porch": dict(sky=((0.004, 0.005, 0.008), (0.003, 0.003, 0.004), (0.001, 0.001, 0.001)),
                         lights=[("POINT", (ctr[0] + 1.3, ctr[1] - 1.1, hi[2] + 0.9), 45.0, kelvin_rgb(2700), 0.06, None, None, None)]),
           "headlight": dict(sky=((0.002, 0.002, 0.003), (0.0015, 0.0015, 0.002), (0.0005,) * 3),
                             lights=[("SPOT", (ctr[0] - 6.0, ctr[1] - 1.5 + dz, lo[2] + 0.65), 900.0, kelvin_rgb(4500), 0.045,
                                      (ctr[0], ctr[1] + dz, lo[2] + 0.35), (math.radians(40), 0.4), None) for dz in (-0.75, 0.75)]),
           "backlight": dict(sky=((0.16, 0.18, 0.21), (0.17, 0.18, 0.19), (0.03, 0.03, 0.025)),
                             lights=[("SUN", (ctr[0], ctr[1] + 5, hi[2]), 4.5, kelvin_rgb(5200), None, (ctr[0], ctr[1], lo[2] + (hi[2] - lo[2]) * 0.7), None, math.radians(0.53))])}
    # sun position: 15 deg above the horizon, behind the plant as seen from the camera
    back = (Vector(ctr) - cam.location); back.z = 0; back.normalize()
    sun_loc = Vector(ctr) + back * 5 + Vector((0, 0, 5 * math.tan(math.radians(15))))
    rig["backlight"]["lights"] = [("SUN", tuple(sun_loc), 4.5, kelvin_rgb(5200), None, tuple(ctr), None, math.radians(0.53))]

    def shoot(name, out, wet=True, cam_=None):
        if ONLY and name not in ONLY and out.stem not in ONLY: return
        clear_lights(); set_wet(wet)
        r = rig[name]; world(sc, *r["sky"])
        for kind, loc, e, col, size_, tgt, spot, ang in r["lights"]:
            add_light(kind, loc, e, col, size_ or 0.05, tgt, spot, ang)
        timings[out.stem] = render(sc, cam_ or cam, out)

    shoot("overcast", EXP / "overcast.png")
    shoot("overcast", EXP / "skyline.png", cam_=kcam)
    shoot("porch", EXP / "porch.png")
    shoot("headlight", EXP / "headlight.png")
    shoot("headlight", EXP / "headlight_dry.png", wet=False)
    shoot("backlight", EXP / "backlight.png")
    sc.render.resolution_x = sc.render.resolution_y = MACRO_RES
    shoot("overcast", EXP / "macro.png", cam_=mcam)
    sc.render.resolution_x = sc.render.resolution_y = RES
    set_wet(True)

    # silhouette (coverage) under overcast, fast
    sc.cycles.samples = 32; world(sc, *rig["overcast"]["sky"]); clear_lights()
    ground.hide_render = True
    timings["silhouette"] = render(sc, cam, EXP / "_sil.png", transparent=True)
    a = np.array(bpy.data.images.load(str(EXP / "_sil.png")).pixels[:], np.float32).reshape(RES, RES, 4)[::-1, :, 3]
    ground.hide_render = False
    write_gray(EXP / "silhouette.png", a)
    (EXP / "_sil.png").unlink()
    ground.hide_render = True
    timings["skyline_silhouette"] = render(sc, kcam, EXP / "_sil.png", transparent=True)
    a = np.array(bpy.data.images.load(str(EXP / "_sil.png")).pixels[:], np.float32).reshape(RES, RES, 4)[::-1, :, 3]
    ground.hide_render = False
    write_gray(EXP / "skyline_silhouette.png", a)
    (EXP / "_sil.png").unlink()

    # class IDs: flat emission per class, 1 sample, box filter (hard IDs)
    saved = {o.name: list(o.data.materials) for o in objs}
    cls_col = {"leaf": (1, 0, 0), "stem": (0, 1, 0), "wood": (0, 0, 1), "moss": (1, 1, 0)}
    cls_mats = {}
    for o in objs:
        for i, m in enumerate(o.data.materials):
            c = cls_col.get((m or {}).get("botany_class", "leaf") if m else "leaf", (1, 0, 1))
            key = tuple(c)
            if key not in cls_mats:
                cm = bpy.data.materials.new(f"_cls{len(cls_mats)}"); cm.use_nodes = True; nt = cm.node_tree; nt.nodes.clear()
                em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (*c, 1)
                op = nt.nodes.new("ShaderNodeOutputMaterial")
                if m and m.use_nodes and any(l.to_socket.name == "Alpha" and l.from_node.bl_idname == "ShaderNodeTexImage" for l in m.node_tree.links):
                    # keep the cut-out: IDs must match what renders
                    img = next(n.image for n in m.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage" and n.image)
                    tx = nt.nodes.new("ShaderNodeTexImage"); tx.image = img
                    tr = nt.nodes.new("ShaderNodeBsdfTransparent"); mx = nt.nodes.new("ShaderNodeMixShader")
                    nt.links.new(tx.outputs["Alpha"], mx.inputs[0]); nt.links.new(tr.outputs[0], mx.inputs[1]); nt.links.new(em.outputs[0], mx.inputs[2])
                    nt.links.new(mx.outputs[0], op.inputs[0])
                else:
                    nt.links.new(em.outputs[0], op.inputs[0])
                cls_mats[key] = cm
            o.data.materials[i] = cls_mats[key]
    world(sc, (0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0); ground.hide_render = True
    sc.cycles.samples = 1; sc.cycles.use_adaptive_sampling = False; sc.cycles.pixel_filter_type = "BOX"; sc.cycles.filter_width = 0.01
    timings["classes"] = render(sc, cam, EXP / "classes.png")
    for o in objs:
        for i, m in enumerate(saved[o.name]): o.data.materials[i] = m
    sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"; sc.cycles.filter_width = 1.5; sc.cycles.use_adaptive_sampling = True
    ground.hide_render = False

    # dark: everything off -> emission only
    sc.cycles.samples = 16; clear_lights(); world(sc, (0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0)
    timings["dark"] = render(sc, cam, EXP / "dark.png")

    # shadow ground truth: orthographic top-down, vertical sun, white receiver, plant invisible to the camera
    sc.cycles.samples = int(S.get("shadow_samples", 256))
    od = bpy.data.cameras.new("_stage_ortho"); od.type = "ORTHO"; od.ortho_scale = float(max(hi[0] - lo[0], hi[1] - lo[1]) * 1.0)
    ocam = bpy.data.objects.new("_stage_ortho", od); sc.collection.objects.link(ocam)
    ocam.location = (ctr[0], ctr[1], hi[2] + 2.0); ocam.rotation_euler = (0, 0, 0)
    sc.render.resolution_x = sc.render.resolution_y = int(S.get("shadow_res", 256))
    wm = bpy.data.materials.new("_stage_white"); wm.use_nodes = True
    wb = wm.node_tree.nodes["Principled BSDF"]; wb.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1); wb.inputs["Roughness"].default_value = 1.0
    ground.data.materials[0] = wm
    for o in objs: o.visible_camera = False; o.visible_glossy = False
    clear_lights(); world(sc, (0, 0, 0), (0, 0, 0), (0, 0, 0), 0.0)
    add_light("SUN", (ctr[0], ctr[1], hi[2] + 3), 3.0, (1, 1, 1), angle=math.radians(0.53), target=(ctr[0], ctr[1], lo[2]))
    timings["shadow_gt"] = render(sc, ocam, EXP / "shadow_gt.png")
    for o in objs: o.hide_render = True
    timings["shadow_ref"] = render(sc, ocam, EXP / "shadow_ref.png")
    for o in objs: o.hide_render = False; o.visible_camera = True; o.visible_glossy = True
    sc.view_settings.view_transform = "Standard"

    # sorted per-ray reference through the same footprint (orthographic square around the centre)
    half = od.ortho_scale / 2
    t = time.time()
    if not ONLY or "deep_shadow" in ONLY:
        ds = deep_shadow(objs, ((ctr[0] - half, ctr[1] - half, lo[2]), (ctr[0] + half, ctr[1] + half, hi[2])),
                         n=int(S.get("deep_n", 96)), max_hits=128)
        np.savez_compressed(EXP / "deep_shadow.npz", **ds)
    timings["deep_shadow"] = round(time.time() - t, 2)

    stats = {"device": dev, "samples": SPP, "res": RES, "macro_res": MACRO_RES, "triangles": tris, "objects": [o.name for o in objs],
             "bounds": [lo.round(4).tolist(), hi.round(4).tolist()], "size_m": round(size, 4), "macro_focus": list(focus),
             "materials": material_audit(), "timings_s": timings, "stage_s": round(time.time() - t0, 2),
             "blender": bpy.app.version_string, "view_transform": "Standard", "denoiser": None,
             "rigs": {"overcast": "sky zenith 0.95-1.08 / horizon 0.85-0.9", "porch": "point 45 W 2700 K r 6 cm",
                      "headlight": "2x spot 900 W 4500 K r 4.5 cm, 1.5 m apart, 0.65 m high, 6 m away",
                      "backlight": "sun 4.5 W/m2 5200 K 0.53 deg, 15 deg elevation behind the plant"}}
    (EXP / "scene_stats.json").write_text(json.dumps(stats, indent=1))
    print("RESULT", json.dumps({"triangles": tris, "stage_s": stats["stage_s"], "device": dev}))


def write_gray(path, a):
    img = bpy.data.images.new("_g", a.shape[1], a.shape[0], alpha=False, float_buffer=True)
    rgba = np.dstack([a, a, a, np.ones_like(a)])[::-1].astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path); img.file_format = "PNG"; img.save()
    bpy.data.images.remove(img)


main()
