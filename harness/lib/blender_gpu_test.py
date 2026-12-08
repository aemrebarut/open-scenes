"""Worker smoke test: a tiny foggy street-lamp scene rendered with Cycles on whichever GPU is visible.
usage: CUDA_VISIBLE_DEVICES=<n> blender -b --factory-startup -P blender_gpu_test.py -- <out.png>"""
import sys, time, bpy

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
kind = None
for k in ("OPTIX", "CUDA"):
    try:
        prefs.compute_device_type = k
        prefs.get_devices()
        if any(d.type == k for d in prefs.devices):
            kind = k
            break
    except Exception as e:  # device type not available in this build or driver
        print("device type", k, "unavailable:", e)
used = []
for d in prefs.devices:
    d.use = d.type == kind
    if d.use:
        used.append(d.name)
scene.cycles.device = "GPU" if kind else "CPU"
scene.cycles.samples = 256
scene.cycles.use_denoising = False
scene.render.resolution_x, scene.render.resolution_y = 1280, 720
scene.render.filepath = out

def mat(name, color, rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m

bpy.ops.mesh.primitive_plane_add(size=60)
bpy.context.object.data.materials.append(mat("road", (0.05, 0.05, 0.06), 0.35))
for x in (-5, 5):
    bpy.ops.mesh.primitive_cube_add(location=(x, 8, 4), scale=(1, 14, 4))
    bpy.context.object.data.materials.append(mat("wall", (0.35, 0.33, 0.3)))
bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=6, location=(3.6, 12, 3))
bpy.context.object.data.materials.append(mat("post", (0.1, 0.1, 0.1)))
bpy.ops.object.light_add(type="POINT", location=(3.3, 12, 6))
lamp = bpy.context.object.data
lamp.energy, lamp.color, lamp.shadow_soft_size = 4000, (1.0, 0.62, 0.25), 0.12
# Fog: one volume box over the street.
bpy.ops.mesh.primitive_cube_add(location=(0, 10, 5), scale=(12, 20, 6))
fog = bpy.data.materials.new("fog")
fog.use_nodes = True
nt = fog.node_tree
nt.nodes.clear()
vol = nt.nodes.new("ShaderNodeVolumePrincipled")
vol.inputs["Density"].default_value = 0.035
vol.inputs["Anisotropy"].default_value = 0.6
nt.links.new(vol.outputs["Volume"], nt.nodes.new("ShaderNodeOutputMaterial").inputs["Volume"])
bpy.context.object.data.materials.append(fog)
world = bpy.data.worlds.new("dusk")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.02, 0.025, 0.09, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
scene.world = world
bpy.ops.object.camera_add(location=(0, -6, 1.6), rotation=(1.5708, 0, 0))
bpy.context.object.data.lens = 33
scene.camera = bpy.context.object

t = time.time()
bpy.ops.render.render(write_still=True)
print(f"RESULT blender={bpy.app.version_string} device={kind or 'CPU'} gpus={used} seconds={time.time() - t:.1f} out={out}")
