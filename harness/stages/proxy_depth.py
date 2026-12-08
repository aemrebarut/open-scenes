"""Depth proxy: the scene as geometry, straight from the depth read, with real lamps and real fog, rendered once per
light. It is not the final proxy (that is modelled: walls, roofs, a lantern), but it answers the first question:
does physically rendered light land where the plate says it does?

run:  CUDA_VISIBLE_DEVICES=<n> tools/blender/run -b --factory-startup -P harness/stages/proxy_depth.py -- <scene_dir> [samples=256] [sigma=.. g=.. tag=..]
reads   <scene_dir>/read/moge_raw.npz (points, mask, intrinsics), <scene_dir>/bundle/bundle.json (lamp positions)
writes  <scene_dir>/proxy/<tag>/v0.blend, pass_{wall,far,sky}.exr and .npy (linear), proxy_v0.json
"""
import bpy, sys, json, math, time
from pathlib import Path
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
scene_dir = Path(argv[0]).resolve(); samples = int(argv[1]) if len(argv) > 1 else 256
opt = dict(a.split("=") for a in argv[2:])        # sigma=0.02 g=0.7 tag=name albedo=path
out = scene_dir / "proxy" / opt.get("tag", "v0"); out.mkdir(parents=True, exist_ok=True)
STEP, RES = 4, (1376, 768)          # one mesh vertex every 4 plate pixels
FOG_SIGMA, FOG_G = float(opt.get("sigma", 0.045)), float(opt.get("g", 0.7))   # extinction per metre, forward scattering

z = np.load(scene_dir / "read/moge_raw.npz")
pts, mask = z["points"].astype(np.float32), z["mask"].astype(bool)
H, W = mask.shape
K = z["intrinsics"]; fov_x = 2 * math.atan(0.5 / float(K[0, 0]))
bundle = json.loads((scene_dir / "bundle/bundle.json").read_text())

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
to_blender = lambda p: (float(p[0]), float(-p[1]), float(-p[2]))   # OpenCV camera (x right, y down, z forward) -> Blender camera space

# ---- geometry: a grid over the plate, pushed out to the measured points; no faces across depth jumps or into the sky
g = pts[::STEP, ::STEP]; m = mask[::STEP, ::STEP] & np.isfinite(g).all(-1); gh, gw = m.shape
# A lamp's own fixture is part of the depth read. Left in the mesh it would sit against the light and shadow the
# wall behind it, so the mesh is opened for 0.45 m around each lamp.
for key in ("lamp_wall_uv", "lamp_far_uv"):
    u, v = bundle[key]; x, y = int(u * W), int(v * H); win = pts[y - 10:y + 11, x - 10:x + 11][mask[y - 10:y + 11, x - 10:x + 11]]
    if len(win): m &= np.linalg.norm(g - np.median(win, 0), axis=-1) > 0.45
idx = -np.ones((gh, gw), np.int64); idx[m] = np.arange(m.sum())
verts = [to_blender(p) for p in g[m]]
d = g[..., 2]; faces = []
for y in range(gh - 1):
    for x in range(gw - 1):
        q = (idx[y, x], idx[y, x + 1], idx[y + 1, x + 1], idx[y + 1, x])
        if min(q) < 0: continue
        dz = (d[y, x], d[y, x + 1], d[y + 1, x + 1], d[y + 1, x])
        if max(dz) / min(dz) < 1.06: faces.append(q)
mesh = bpy.data.meshes.new("depth_mesh"); mesh.from_pydata(verts, [], faces); mesh.update()
obj = bpy.data.objects.new("depth_mesh", mesh); sc.collection.objects.link(obj)
for p in mesh.polygons: p.use_smooth = True
mat = bpy.data.materials.new("plaster"); mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]; bsdf.inputs["Base Color"].default_value = (0.55, 0.55, 0.55, 1); bsdf.inputs["Roughness"].default_value = 0.9
mesh.materials.append(mat)

# ---- the modelled street's hidden parts (stages/model_street.py): the bodies of the houses behind the walls the camera
# sees, and the ground outside the frame. The depth mesh is a shell with holes at every depth jump; these close it.
if opt.get("model"):
    M = np.load(scene_dir / "proxy/model/solid.npz"); hid = M["hidden"]; hh = float(M["h"]); org = M["origin"]; mup, mex, mez, mg = M["up"], M["ex"], M["ez"], float(M["ground"])
    lvl = lambda c: (lambda q: (float(q[0]), float(q[1]), float(-q[2])))((org[0] + c[0] * hh) * mex + (c[1] * hh + mg) * mup + (org[2] + c[2] * hh) * mez)
    pad = np.pad(hid, 1); bv, bf = [], []
    for ax in range(3):
        o1, o2 = [a for a in range(3) if a != ax]
        for sgn in (-1, 1):
            nb = np.roll(pad, -sgn, axis=ax)[1:-1, 1:-1, 1:-1]
            for cell in np.argwhere(hid & ~nb):
                b0 = cell.copy(); b0[ax] += sgn > 0; quad = []
                for d1, d2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    c = b0.copy(); c[o1] += d1; c[o2] += d2; quad.append(lvl(c))
                bf.append(tuple(range(len(bv), len(bv) + 4))); bv += quad
    G = 0.15; bf.append(tuple(range(len(bv), len(bv) + 4)))
    bv += [(lambda q: (float(q[0]), float(q[1]), float(-q[2])))(x * mex + (mg - G) * mup + zz * mez) for x, zz in ((-80, -30), (80, -30), (80, 140), (-80, 140))]
    bm = bpy.data.meshes.new("model_hidden"); bm.from_pydata(bv, [], bf); bm.update(); bo = bpy.data.objects.new("model_hidden", bm); sc.collection.objects.link(bo); bm.materials.append(mat)
    print("model faces", len(bf))

# ---- camera: at the origin, the plate's field of view
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_fit = "HORIZONTAL"; cam.data.angle_x = fov_x; cam.data.clip_start, cam.data.clip_end = 0.1, 2000
sc.render.resolution_x, sc.render.resolution_y = RES


def at(uv, pull=0.25, fallback_m=32.0):
    """3D position of the surface under plate position uv, pulled toward the camera so a lamp sits in front of it."""
    x, y = int(uv[0] * W), int(uv[1] * H); r = 10
    win = pts[y - r:y + r + 1, x - r:x + r + 1][mask[y - r:y + r + 1, x - r:x + r + 1]]
    if len(win): p = np.median(win, 0)
    else:
        ray = np.array([(uv[0] - 0.5) / float(K[0, 0]), (uv[1] - 0.5) / float(K[1, 1]) * 1.0, 1.0]); p = ray * fallback_m
    p = p * (1 - pull / np.linalg.norm(p))
    return to_blender(p), bool(len(win))


def lamp(name, uv, watts, radius):
    L = bpy.data.lights.new(name, "POINT"); L.energy = watts; L.color = (1.0, 0.55, 0.2); L.shadow_soft_size = radius
    o = bpy.data.objects.new(name, L); o.location, measured = at(uv); sc.collection.objects.link(o)
    return o, measured

wall, wall_measured = lamp("wall", bundle["lamp_wall_uv"], 400, 0.07)
far, far_measured = lamp("far", bundle["lamp_far_uv"], 400, 0.07)

# ---- fog: one box of even fog around everything
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -70)); fog = bpy.context.active_object; fog.name = "fog"; fog.scale = (160, 60, 160)
fm = bpy.data.materials.new("fog"); fm.use_nodes = True; nt = fm.node_tree; nt.nodes.clear()
vol = nt.nodes.new("ShaderNodeVolumePrincipled"); vol.inputs["Density"].default_value = FOG_SIGMA; vol.inputs["Anisotropy"].default_value = FOG_G
vol.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1)
nt.links.new(vol.outputs["Volume"], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"]); fog.data.materials.append(fm)

# ---- sky: even blue dusk light
world = bpy.data.worlds.new("dusk"); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]; bg.inputs["Color"].default_value = (0.16, 0.19, 0.42, 1)

# ---- Cycles on the GPU
sc.render.engine = "CYCLES"; prefs = bpy.context.preferences.addons["cycles"].preferences
device = "CPU"
for kind in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = kind; prefs.get_devices()
        if any(dv.type == kind for dv in prefs.devices):
            for dv in prefs.devices: dv.use = dv.type == kind
            device = kind; break
    except Exception: pass
sc.cycles.device = "GPU" if device != "CPU" else "CPU"
sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.cycles.volume_bounces = 2; sc.cycles.max_bounces = 6
sc.render.image_settings.file_format = "OPEN_EXR"; sc.render.image_settings.color_depth = "32"
sc.view_settings.view_transform = "Standard"
bpy.ops.wm.save_as_mainfile(filepath=str(out / "v0.blend"))

times = {}
for name, w_on, f_on, sky in (("wall", 1, 0, 0), ("far", 0, 1, 0), ("sky", 0, 0, 1)):
    wall.hide_render, far.hide_render = not w_on, not f_on; bg.inputs["Strength"].default_value = sky
    sc.render.filepath = str(out / f"pass_{name}.exr"); t0 = time.time(); bpy.ops.render.render(write_still=True); times[name] = round(time.time() - t0, 1)
    img = bpy.data.images.load(str(out / f"pass_{name}.exr")); a = np.array(img.pixels[:], np.float32).reshape(RES[1], RES[0], 4)[::-1, :, :3]
    np.save(out / f"pass_{name}.npy", a); bpy.data.images.remove(img)

report = {"device": device, "samples": samples, "render_s": times, "verts": len(verts), "faces": len(faces), "fov_x_deg": round(math.degrees(fov_x), 2),
          "fog_sigma_per_m": FOG_SIGMA, "fog_g": FOG_G, "wall_lamp_m": [round(v, 2) for v in wall.location], "far_lamp_m": [round(v, 2) for v in far.location],
          "wall_lamp_measured": wall_measured, "far_lamp_measured": far_measured}
(out / "proxy_v0.json").write_text(json.dumps(report, indent=1)); print("RESULT", json.dumps(report))
