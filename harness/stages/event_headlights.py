"""Event: a car turns behind the camera and its headlights sweep the street. Rendered through the proxy as a few
key positions of the sweep; the browser fades from one to the next. The proxy is lit from the camera's side here,
which is where a depth mesh is complete.

run (Blender): harness/stages/event_headlights.py -- <scene_dir> <proxy_tag> [keys=7] [samples=192]
  opens <scene_dir>/proxy/<tag>/v0.blend, writes proxy/<tag>/headlights_<i>.npy (linear, grey surfaces)
"""
import bpy, sys, math, json
from pathlib import Path
import numpy as np
argv = sys.argv[sys.argv.index("--") + 1:]; P = Path(argv[0]).resolve() / "proxy" / argv[1]
keys = int(argv[2]) if len(argv) > 2 else 12; samples = int(argv[3]) if len(argv) > 3 else 160
for old in P.glob("headlights_*.npy"): old.unlink()
bpy.ops.wm.open_mainfile(filepath=str(P / "v0.blend")); sc = bpy.context.scene
for o in sc.objects:
    if o.type == "LIGHT": o.hide_render = True
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0
prefs = bpy.context.preferences.addons["cycles"].preferences; prefs.compute_device_type = "OPTIX"; prefs.get_devices()
for dv in prefs.devices: dv.use = dv.type == "OPTIX"
sc.cycles.device = "GPU"; sc.cycles.samples = samples
# Camera at the origin looking down -Z, y up. The car is 5 m behind and 2.5 m to the left, lamps 0.65 m above a
# ground taken as 1.5 m below the camera; it turns from facing right-of-frame to left-of-frame as it passes.
# Dipped beams, not plain cones. A dipped headlight throws nearly all its light below a line just under the horizontal
# (so as not to blind who comes the other way): a hot patch a couple of degrees under that line, a broad wash on the
# road nearer the car, and above the line only stray light, a few percent. The same shape is in stages/air.py and in
# web/render_webgpu.js (beamShape); change all three together. Angles in degrees, in the lamp's own frame.
def beam_shape(az, el):
    below = np.clip((0.5 - (el + 0.6)) / 2.0, 0, 1); below = below * below * (3 - 2 * below)
    hot = np.exp(-((el + 2.5) / 4.0) ** 2 - (az / 18.0) ** 2); fore = 0.22 * np.exp(-((el + 2.5) / 14.0) ** 2 - (az / 38.0) ** 2)
    return 0.05 * np.exp(-(el / 25.0) ** 2 - (az / 45.0) ** 2) + below * (hot + fore)
SPAN = 140.0; n = 1024; g = (np.arange(n) + 0.5) / n * SPAN - SPAN / 2; shape = beam_shape(g[None, :], g[:, None]).astype(np.float32)
gobo = bpy.data.images.new("beam", n, n, float_buffer=True, is_data=True); gobo.pixels = np.dstack([shape] * 3 + [np.ones_like(shape)]).ravel().tolist()
lamps = []
for i in range(2):
    L = bpy.data.lights.new(f"head{i}", "SPOT"); L.energy = 9000; L.color = (1.0, 0.86, 0.68); L.spot_size = math.radians(SPAN - 2); L.spot_blend = 0.05; L.shadow_soft_size = 0.06
    L.use_nodes = True; nt = L.node_tree; em = nt.nodes["Emission"]; N = nt.nodes.new; lk = nt.links.new
    tc, sep, neg, a1, a2, u1, u2, cmb, tex = N("ShaderNodeTexCoord"), N("ShaderNodeSeparateXYZ"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeMath"), N("ShaderNodeCombineXYZ"), N("ShaderNodeTexImage")
    neg.operation = "MULTIPLY"; neg.inputs[1].default_value = -1; a1.operation = a2.operation = "ARCTAN2"; u1.operation = u2.operation = "MULTIPLY_ADD"
    for u in (u1, u2): u.inputs[1].default_value = 1 / math.radians(SPAN); u.inputs[2].default_value = 0.5
    tex.image = gobo; tex.extension = "CLIP"; tex.interpolation = "Linear"
    lk(tc.outputs["Normal"], sep.inputs[0]); lk(sep.outputs["Z"], neg.inputs[0]); lk(sep.outputs["X"], a1.inputs[0]); lk(neg.outputs[0], a1.inputs[1]); lk(sep.outputs["Y"], a2.inputs[0]); lk(neg.outputs[0], a2.inputs[1])
    lk(a1.outputs[0], u1.inputs[0]); lk(a2.outputs[0], u2.inputs[0]); lk(u1.outputs[0], cmb.inputs["X"]); lk(u2.outputs[0], cmb.inputs["Y"]); lk(cmb.outputs[0], tex.inputs["Vector"]); lk(tex.outputs["Color"], em.inputs["Strength"])
    o = bpy.data.objects.new(f"head{i}", L); sc.collection.objects.link(o); lamps.append(o)
res = (sc.render.resolution_x, sc.render.resolution_y); meta = []
# Real Ackermann right-hand turning arc behind the camera (zero sideways crabbing: velocity is strictly tangent to yaw).
# Car path may be overridden per scene in scene.json["events"] (id="headlights")["car"].
default_car = {"mode": "arc", "xc": 3.8, "zc": 8.8, "radius": 5.5, "y": -0.85, "yaw_deg": [-84, 88], "dip_deg": 0, "edge_deg": 69, "core_deg": 60, "beam": "dipped", "soft_size": 0.06}
car = dict(default_car)
sd_json = Path(argv[0]).resolve() / "scene.json"
if sd_json.exists():
    for _ev in json.loads(sd_json.read_text()).get("events", []):
        if _ev.get("id") == "headlights" and isinstance(_ev.get("car"), dict):
            car.update(_ev["car"])
            break
for o in lamps:
    o.data.shadow_soft_size = float(car.get("soft_size", 0.06))
(P / "headlights_car.json").write_text(json.dumps(car, indent=1))
dip_rad = math.radians(car.get("dip_deg", 0.0))
for k in range(keys):
    a = k / (keys - 1); yaw = math.radians(car["yaw_deg"][0] + (car["yaw_deg"][1] - car["yaw_deg"][0]) * a)
    if car.get("mode") == "arc":
        cx = car["xc"] - car["radius"] * math.cos(yaw); cz = car["zc"] - car["radius"] * math.sin(yaw)
    else:
        cx = car["x"][0] + (car["x"][1] - car["x"][0]) * a
        cz = car["z_behind"] - car.get("z_swing", 0.0) * math.sin(math.pi * a)
    for i, o in enumerate(lamps):
        side = (i - 0.5) * 1.4; o.location = (cx + side * math.cos(yaw), car["y"], cz + side * math.sin(yaw))
        o.rotation_euler = (-dip_rad, -yaw, 0)          # a spot looks down its -Z; dip_deg tilts pitch into the scene if camera is elevated
    sc.render.filepath = str(P / f"headlights_{k}.exr"); bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath); px = np.array(img.pixels[:], np.float32).reshape(res[1], res[0], 4)[::-1, :, :3]
    np.save(P / f"headlights_{k}.npy", px); bpy.data.images.remove(img); meta.append({"yaw_deg": round(math.degrees(yaw), 1), "x": round(cx, 2), "z": round(cz, 2), "mean": float(px.mean())})
print("RESULT", json.dumps(meta))
