#!/usr/bin/env python3
"""Renders photorealistic subtly-rotating studio turntable videos (1920x1080 @ 30fps, 4.0s = 120f)
on Apple Silicon Metal GPU (Blender 5.2 Cycles + AgX + OpenImageDenoise) for all 4 hero vehicles:
  1. 02A Player-Guided Autonomous Carrier (Quixel Megascans 8-layer PBR)
  2. 2046 Highland Micro-Jeep (Marso Studio I2M + Quixel Rubber + physical glass)
  3. 03H Highland Orb-Recon Drone (forged carbon / copper stator / titanium .blend)
  4. 01C Louver Interceptor (open-bore ducted lift fan .blend)

Usage:
  blender --background --python tools/render_vehicle_turntables.py [-- --only carrier|jeep|drone|interceptor]
"""
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "showcase" / "out" / "turntables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FPS = 30
N_FRAMES = 96  # 3.2 s smooth subtle hero turntable arc @ 30 fps
RES_X, RES_Y = 1920, 1080
SAMPLES = 36


def enable_metal_cycles(scene):
    scene.render.engine = "CYCLES"
    # Keep persistent data OFF on Blender 5.2 Metal GPU so rotating bone-parented & multi-scene
    # turntables never hit stale BVH/shader caches mid-sequence!
    scene.render.use_persistent_data = False
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    used_gpu = False
    for d in prefs.devices:
        if d.type == "METAL":
            d.use = True
            used_gpu = True
        else:
            d.use = False
    scene.cycles.device = "GPU" if used_gpu else "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.020
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 6
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.sample_clamp_indirect = 6.0
    scene.render.resolution_x = RES_X
    scene.render.resolution_y = RES_Y
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = -0.35
    print(f"  Cycles device={scene.cycles.device} samples={SAMPLES} res={RES_X}x{RES_Y}")


def setup_obsidian_studio(scene, scale_m: float = 1.2):
    """Dark warm-obsidian minimalist automotive studio (#13110E backdrop, subtle satin slate floor, 3-point cinema softboxes)."""
    world = bpy.data.worlds.new("ObsidianStudio")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    # Linear equivalent of warm obsidian #13110E (~0.006 linear)
    bg.inputs[0].default_value = (0.0068, 0.0058, 0.0046, 1.0)
    bg.inputs[1].default_value = 1.0

    # Large dark satin floor disc at Z = 0.0 (subtle velvety reflection + grounded shadow)
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=scale_m * 14.0, fill_type="NGON", location=(0, 0, 0))
    fl = bpy.context.active_object
    fl.name = "StudioFloor"
    mf = bpy.data.materials.new("ObsidianFloor")
    mf.use_nodes = True
    fnt = mf.node_tree
    bsdf = fnt.nodes["Principled BSDF"]
    is_small = scale_m < 0.75
    bsdf.inputs["Base Color"].default_value = (0.0038, 0.0034, 0.0030, 1.0) if is_small else (0.007, 0.0065, 0.0058, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.88 if is_small else 0.36
    bsdf.inputs["Specular IOR Level"].default_value = 0.008 if is_small else 0.16
    # Subtle micro-roughness variation on floor using Quixel Dirty Metal if available
    dirty_p = ROOT / "scenes/02a-night-laundry/quixel_refs/dirty_metal_imp/Dirty_Metal_rmmodbdp_2K_Roughness.jpg"
    if dirty_p.exists() and not is_small:
        tex = fnt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(dirty_p))
        tex.image.colorspace_settings.name = "Non-Color"
        tc = fnt.nodes.new("ShaderNodeTexCoord")
        mp = fnt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (12.0, 12.0, 12.0)
        mr = fnt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.42
        mr.inputs["From Max"].default_value = 0.58
        mr.inputs["To Min"].default_value = 0.28
        mr.inputs["To Max"].default_value = 0.44
        fnt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        fnt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
        fnt.links.new(tex.outputs["Color"], mr.inputs["Value"])
        fnt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    fl.data.materials.append(mf)

    def add_area(name, loc, aim_pt, energy, sx, sy, color, spread_deg=95.0):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy * (scale_m ** 2)
        ld.shape = "RECTANGLE"
        ld.size = sx * scale_m
        ld.size_y = sy * scale_m
        ld.color = color
        if hasattr(ld, "spread"):
            ld.spread = math.radians(spread_deg)
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = tuple(c * scale_m for c in loc)
        d = Vector(tuple(c * scale_m for c in aim_pt)) - lo.location
        lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return lo

    # 1. Overhead long automotive strip softbox (crisp bevel catchlights without blowing out dark obsidian floor!)
    top_e = 36.0 if is_small else 68.0
    rim_e = 44.0 if is_small else 64.0
    add_area("KeyStripTop", (0.25, 0.20, 2.55), (0.0, 0.0, 0.34), top_e, 2.2, 0.48, (1.0, 0.96, 0.92), spread_deg=68.0)
    # 2. Front-left warm tungsten key-fill (3600K) — models front 3/4 surfaces & tire tread cleanly
    add_area("WarmKeyFront", (2.35, 1.75, 1.05), (0.0, 0.0, 0.35), 42.0, 1.25, 0.75, (1.0, 0.85, 0.70), spread_deg=72.0)
    # 3. Rear-right cool grazing rim strip (6800K) — crisp industrial silhouette edge!
    add_area("CoolRimBack", (-2.15, -1.85, 1.25), (0.0, 0.0, 0.38), rim_e, 1.65, 0.45, (0.70, 0.83, 1.0), spread_deg=64.0)
    # 4. Subtle low front bounce so underbody suspension & arches read cleanly
    add_area("LowFill", (1.85, 0.55, 0.28), (0.0, 0.0, 0.26), 9.0, 1.1, 0.30, (0.90, 0.93, 0.98), spread_deg=90.0)


def read_hmesh(path: Path):
    data = path.read_bytes()
    magic, nv, nt = struct.unpack_from("<8sII", data, 0)
    assert magic == b"HMESH001", f"Bad magic {magic}"
    v_off = 16
    i_off = v_off + nv * 48
    verts = np.frombuffer(data, dtype="<f4", count=nv * 12, offset=v_off).reshape(nv, 12)
    tris = np.frombuffer(data, dtype="<u4", count=nt * 3, offset=i_off).reshape(nt, 3)
    return verts, tris


def build_mesh_from_hmesh(name: str, verts: np.ndarray, tris: np.ndarray, mats_by_mid: dict, default_mat,
                          part_offsets=None, part_transforms=None):
    """Creates a clean Blender mesh preserving exact split normals, UVs, per-matId slots & optional part transforms."""
    pos = verts[:, :3].copy()
    nrm = verts[:, 3:6].copy()
    pids = np.rint(verts[:, 11]).astype(np.int32)
    if part_offsets:
        for pid, dz in part_offsets.items():
            pos[pids == pid, 2] += dz
    if part_transforms:
        for pid, M in part_transforms.items():
            mask = pids == pid
            if np.any(mask):
                R = np.array(M.to_3x3(), dtype=np.float32)
                t = np.array(M.translation, dtype=np.float32)
                pos[mask] = pos[mask] @ R.T + t
                nrm[mask] = nrm[mask] @ R.T

    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(p) for p in pos], [], [tuple(t) for t in tris])
    uv_layer = me.uv_layers.new(name="UVMap")

    # Map mat_id -> slot index
    tri_mids = np.rint(verts[tris[:, 0], 8] * 16.0).astype(np.int32)
    unique_mids = sorted(set(int(m) for m in tri_mids))
    mid_to_slot = {}
    for m in unique_mids:
        mat = mats_by_mid.get(m, default_mat)
        mid_to_slot[m] = len(me.materials)
        me.materials.append(mat)

    for pi, poly in enumerate(me.polygons):
        poly.material_index = mid_to_slot[int(tri_mids[pi])]
        poly.use_smooth = True
        for li in poly.loop_indices:
            vi = me.loops[li].vertex_index
            uv_layer.data[li].uv = (float(verts[vi, 6]), 1.0 - float(verts[vi, 7]))

    me.normals_split_custom_set_from_vertices([tuple(n) for n in nrm])
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def make_pbr_mat(name, alb_path=None, nrm_path=None, rgh_path=None, met_path=None, orm_path=None,
                 base_color=(0.2, 0.2, 0.2, 1.0), rough=0.4, metal=0.0, nrm_str=0.8, coat=0.0, coat_rough=0.2,
                 uv_scale=1.0, em_col=None, em_str=0.0, tint=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
    if em_col is not None and em_str > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*em_col, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (uv_scale, uv_scale, uv_scale)
    nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])

    def add_tex(path, non_color=False):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(path))
        if non_color:
            t.image.colorspace_settings.name = "Non-Color"
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    if alb_path and Path(alb_path).exists():
        ta = add_tex(alb_path, False)
        if tint is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["B"].default_value = (*tint, 1.0)
            nt.links.new(ta.outputs["Color"], mix.inputs["A"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
    if orm_path and Path(orm_path).exists():
        to = add_tex(orm_path, True)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(to.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    else:
        if rgh_path and Path(rgh_path).exists():
            tr = add_tex(rgh_path, True)
            nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])
        if met_path and Path(met_path).exists():
            tm = add_tex(met_path, True)
            nt.links.new(tm.outputs["Color"], bsdf.inputs["Metallic"])
    if nrm_path and Path(nrm_path).exists():
        tn = add_tex(nrm_path, True)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nrm_str
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def encode_mp4(frame_dir: Path, out_mp4: Path):
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(FPS),
        "-i", str(frame_dir / "f_%04d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    print(f"  Encoded {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)")


def render_turntable_sequence(scene, pivot_obj, cam_loc, aim_pt, lens_mm, fstop,
                              yaw_start_deg, yaw_end_deg, out_mp4: Path,
                              hover_amp_m: float = 0.0, spin_objs=None):
    cam_d = bpy.data.cameras.new("StudioCam")
    cam_d.lens = lens_mm
    cam_d.clip_start = 0.02
    cam_d.clip_end = 100.0
    cam_d.dof.use_dof = True
    cam_d.dof.focus_distance = (Vector(cam_loc) - Vector(aim_pt)).length * 0.94
    cam_d.dof.aperture_fstop = fstop
    cam_o = bpy.data.objects.new("StudioCam", cam_d)
    scene.collection.objects.link(cam_o)
    cam_o.location = Vector(cam_loc)
    cam_o.rotation_euler = (Vector(aim_pt) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o

    base_z = pivot_obj.location.z
    preview_only = "--preview-stills" in sys.argv
    if preview_only:
        yaw = math.radians(0.5 * (yaw_start_deg + yaw_end_deg))
        pivot_obj.rotation_euler = (0.0, 0.0, yaw)
        still_p = out_mp4.with_suffix(".preview.png")
        scene.render.filepath = str(still_p)
        bpy.ops.render.render(write_still=True)
        print(f"  Preview still -> {still_p}")
        return

    with tempfile.TemporaryDirectory(prefix="tt_") as td:
        tdir = Path(td)
        for fi in range(N_FRAMES):
            u = fi / max(1, N_FRAMES - 1)
            # Smooth subtle cosine ease-in/out rotation across the hero arc
            e = 0.5 - 0.5 * math.cos(math.pi * u)
            yaw = math.radians(yaw_start_deg + (yaw_end_deg - yaw_start_deg) * e)
            pivot_obj.rotation_euler = (0.0, 0.0, yaw)
            if hover_amp_m > 0.0:
                pivot_obj.location.z = base_z + hover_amp_m * math.sin(u * 2.0 * math.pi)
            if spin_objs:
                for so, spd in spin_objs:
                    so.rotation_euler.z = u * spd * 2.0 * math.pi
            bpy.context.view_layer.update()
            scene.render.filepath = str(tdir / f"f_{fi:04d}.png")
            bpy.ops.render.render(write_still=True)
        encode_mp4(tdir, out_mp4)


# ---------------------------------------------------------------------------
# 1. 02A Player-Guided Autonomous Carrier (8-layer Quixel Megascans PBR)
# ---------------------------------------------------------------------------
def render_carrier():
    print("[1/4] Rendering 02A Player-Guided Autonomous Carrier (Quixel 8-layer PBR)...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    enable_metal_cycles(scene)
    setup_obsidian_studio(scene, scale_m=1.15)

    bundle = ROOT / "scenes/02a-night-laundry/bundle"
    verts, tris = read_hmesh(bundle / "carrier_agv_guided.hmesh")
    ldir = OUT_DIR / "_carrier_layers"

    mats = {}
    for lay in range(8):
        ap, np_, op = ldir / f"a{lay}.png", ldir / f"n{lay}.png", ldir / f"o{lay}.png"
        mats[lay] = make_pbr_mat(
            f"CarLayer{lay}", alb_path=ap, nrm_path=np_, orm_path=op,
            nrm_str=0.82, coat=(0.18 if lay == 0 else 0.0), coat_rough=0.19,
        )

    # Map all 14 mat_ids cleanly to their 8 layers + physical emissives
    mats_by_mid = {
        0: mats[0], 1: mats[1], 2: mats[2], 3: mats[3], 4: mats[4], 5: mats[5],
        6: mats[6], 7: mats[6], 9: mats[7],
        8: make_pbr_mat("CarAmber", base_color=(0.95, 0.42, 0.05, 1.0), rough=0.14, em_col=(1.0, 0.45, 0.06), em_str=5.5),
        10: make_pbr_mat("CarHeadLED", base_color=(1.0, 0.96, 0.88, 1.0), rough=0.06, em_col=(1.0, 0.94, 0.82), em_str=11.0),
        11: make_pbr_mat("CarTailLED", base_color=(0.9, 0.06, 0.05, 1.0), rough=0.08, em_col=(0.96, 0.08, 0.05), em_str=6.0),
        12: make_pbr_mat("CarBayLED", base_color=(1.0, 0.65, 0.25, 1.0), rough=0.15, em_col=(1.0, 0.62, 0.22), em_str=5.5),
        13: make_pbr_mat("CarLiDAR", base_color=(0.012, 0.016, 0.022, 1.0), rough=0.05, metal=0.12, coat=0.5, coat_rough=0.04),
    }

    pivot = bpy.data.objects.new("CarrierPivot", None)
    scene.collection.objects.link(pivot)
    obj = build_mesh_from_hmesh("Carrier02A", verts, tris, mats_by_mid, mats[0], part_offsets={25: 0.095})
    obj.parent = pivot

    render_turntable_sequence(
        scene, pivot,
        cam_loc=(2.75, 1.95, 1.05), aim_pt=(0.0, 0.0, 0.36),
        lens_mm=62.0, fstop=4.0,
        yaw_start_deg=-18.0, yaw_end_deg=24.0,
        out_mp4=OUT_DIR / "turntable_02a_carrier.mp4",
    )


# ---------------------------------------------------------------------------
# 2. 2046 Highland Micro-Jeep (Marso Studio I2M + Quixel Rubber + Physical Glass)
# ---------------------------------------------------------------------------
def render_jeep():
    print("[2/4] Rendering 2046 Highland Micro-Jeep (Marso I2M + Quixel Rubber)...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    enable_metal_cycles(scene)
    setup_obsidian_studio(scene, scale_m=2.3)

    hero = ROOT / "scenes/03-forest-house/terrain/hero_assets"
    mroot = ROOT / "scenes/03-forest-house/assets/materials"
    qrub = ROOT / "scenes/02a-night-laundry/quixel_refs/rubber_vulcanized"

    v_body, t_body = read_hmesh(hero / "scene03_jeep.hmesh")
    v_glass, t_glass = read_hmesh(hero / "scene03_jeep_glass.hmesh")

    m_paint = make_pbr_mat(
        "JeepPaint",
        alb_path=mroot / "jeep_slate_blue_paint/albedo_clean.png",
        nrm_path=mroot / "jeep_slate_blue_paint/normal_clean.png",
        rgh_path=mroot / "jeep_slate_blue_paint/roughness_clean.png",
        metal=0.08, nrm_str=0.65, coat=0.32, coat_rough=0.14, uv_scale=1.6,
    )
    m_steel = make_pbr_mat(
        "JeepDarkSteel",
        alb_path=mroot / "jeep_dark_chassis_steel/albedo.png",
        nrm_path=mroot / "jeep_dark_chassis_steel/normal.png",
        rgh_path=mroot / "jeep_dark_chassis_steel/roughness.png",
        met_path=mroot / "jeep_dark_chassis_steel/metallic.png",
        nrm_str=0.75, uv_scale=2.0, tint=(0.45, 0.46, 0.48),
    )
    m_alu = make_pbr_mat("JeepAlu", base_color=(0.56, 0.58, 0.61, 1.0), rough=0.28, metal=0.92)
    m_rim = make_pbr_mat(
        "JeepOliveRim",
        alb_path=mroot / "jeep_olive_steel_rim/albedo_clean.png",
        nrm_path=mroot / "jeep_olive_steel_rim/normal.png",
        rgh_path=mroot / "jeep_olive_steel_rim/roughness.png",
        metal=0.18, nrm_str=0.70, coat=0.14, coat_rough=0.24, uv_scale=1.8,
    )
    m_rub = make_pbr_mat(
        "JeepTireRubber",
        alb_path=qrub / "Rubber_scgudevp_2K_BaseColor.jpg",
        nrm_path=qrub / "Rubber_scgudevp_2K_Normal.jpg",
        rough=0.66, metal=0.0, nrm_str=0.80, uv_scale=3.0, tint=(0.75, 0.75, 0.76),
    )
    m_coil = make_pbr_mat("JeepCoil", base_color=(0.06, 0.065, 0.07, 1.0), rough=0.38, metal=0.75)
    m_chrome = make_pbr_mat("JeepChrome", base_color=(0.88, 0.90, 0.92, 1.0), rough=0.08, metal=0.98)
    m_head = make_pbr_mat("JeepHead", base_color=(1.0, 0.94, 0.80, 1.0), rough=0.06, em_col=(1.0, 0.91, 0.72), em_str=10.5)
    m_amb = make_pbr_mat("JeepAmber", base_color=(0.95, 0.44, 0.05, 1.0), rough=0.12, em_col=(1.0, 0.46, 0.06), em_str=4.5)
    m_tail = make_pbr_mat("JeepTail", base_color=(0.88, 0.05, 0.04, 1.0), rough=0.10, em_col=(0.95, 0.08, 0.05), em_str=5.0)
    m_hv = make_pbr_mat("JeepHVOrange", base_color=(0.86, 0.24, 0.04, 1.0), rough=0.36, metal=0.0)
    m_int = make_pbr_mat("JeepInterior", base_color=(0.04, 0.042, 0.045, 1.0), rough=0.72, metal=0.0)
    m_rope = make_pbr_mat("JeepRope", base_color=(0.36, 0.38, 0.40, 1.0), rough=0.76, metal=0.0)

    # Thin-walled tinted automotive cabin glass (crisp reflections + clean view into dark RHD cabin & steering wheel!)
    m_glass = bpy.data.materials.new("JeepGlass")
    m_glass.use_nodes = True
    gbsdf = m_glass.node_tree.nodes["Principled BSDF"]
    gbsdf.inputs["Base Color"].default_value = (0.04, 0.07, 0.06, 1.0)
    gbsdf.inputs["Roughness"].default_value = 0.025
    gbsdf.inputs["IOR"].default_value = 1.52
    gbsdf.inputs["Alpha"].default_value = 0.28
    if "Coat Weight" in gbsdf.inputs:
        gbsdf.inputs["Coat Weight"].default_value = 0.85
        gbsdf.inputs["Coat Roughness"].default_value = 0.02

    mats_by_mid = {
        0: m_paint, 1: m_steel, 2: m_alu, 3: m_rim, 4: m_rub, 5: m_coil,
        6: m_chrome, 7: m_head, 8: m_amb, 9: m_tail, 10: m_hv, 11: m_int, 12: m_glass, 13: m_rope,
    }

    # Apply exact live WebGPU bottom-cowl parked wiper transform (scene03_jeep_sim.js lines 820-824)
    # Re-anchors Part 33 (P_WIPER) from bind-space top pivot onto lower windshield cowl spindle!
    wp_bind = Vector((0.29, -0.22, 1.55))
    wp_cowl = Vector((0.525, -0.30, 1.175))
    w_ax = Vector((0.889, 0.0, 0.458)).normalized()
    Rw = Matrix.Rotation(0.80, 4, w_ax)
    Mw = Matrix.Translation(wp_cowl - (Rw @ wp_bind)) @ Rw

    pivot = bpy.data.objects.new("JeepPivot", None)
    scene.collection.objects.link(pivot)
    o_body = build_mesh_from_hmesh("JeepBody", v_body, t_body, mats_by_mid, m_paint, part_transforms={33: Mw})
    o_glass = build_mesh_from_hmesh("JeepGlassObj", v_glass, t_glass, {12: m_glass}, m_glass)
    o_body.parent = pivot
    o_glass.parent = pivot

    render_turntable_sequence(
        scene, pivot,
        cam_loc=(6.25, 4.25, 2.08), aim_pt=(0.0, 0.0, 0.78),
        lens_mm=62.0, fstop=4.5,
        yaw_start_deg=-22.0, yaw_end_deg=20.0,
        out_mp4=OUT_DIR / "turntable_03h_jeep.mp4",
    )


# ---------------------------------------------------------------------------
# 3. 03H Highland Orb-Recon Drone (.blend)
# ---------------------------------------------------------------------------
def render_drone():
    print("[3/4] Rendering 03H Highland Orb-Recon Drone...")
    blend_p = ROOT / "scenes/03-forest-house/assets/blender/scene03_highland_drone.blend"
    bpy.ops.wm.open_mainfile(filepath=str(blend_p))
    scene = bpy.context.scene
    # Remove any old cameras/lights/floors from the source blend
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT") or "floor" in o.name.lower() or "ground" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)

    enable_metal_cycles(scene)
    setup_obsidian_studio(scene, scale_m=0.65)

    pivot = bpy.data.objects.new("DronePivot", None)
    scene.collection.objects.link(pivot)
    # Center & elevate 0.24 m above obsidian floor (drone Z in [-0.25, +0.03] -> lift +0.39 m)
    roots = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "StudioFloor" and o.parent is None]
    for o in roots:
        o.parent = pivot
    pivot.location = (0.0, 0.0, 0.38)

    render_turntable_sequence(
        scene, pivot,
        cam_loc=(1.55, 1.12, 0.68), aim_pt=(0.0, 0.0, 0.27),
        lens_mm=65.0, fstop=7.1,
        yaw_start_deg=-26.0, yaw_end_deg=22.0,
        out_mp4=OUT_DIR / "turntable_03h_drone.mp4",
        hover_amp_m=0.008,
    )


# ---------------------------------------------------------------------------
# 4. 01C Louver Interceptor (.blend)
# ---------------------------------------------------------------------------
def render_interceptor():
    print("[4/4] Rendering 01C Louver Interceptor...")
    blend_p = ROOT / "scenes/01c-dusk-corner/machines/louver_interceptor/louver_interceptor.blend"
    bpy.ops.wm.open_mainfile(filepath=str(blend_p))
    scene = bpy.context.scene
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT") or "floor" in o.name.lower() or "wall" in o.name.lower():
            bpy.data.objects.remove(o, do_unlink=True)
        elif o.animation_data:
            o.animation_data_clear()

    enable_metal_cycles(scene)
    setup_obsidian_studio(scene, scale_m=0.45)

    # Compute mesh centroid across all craft meshes (including armature-parented ones!)
    top_roots = [o for o in bpy.data.objects if o.parent is None and o.name != "StudioFloor" and o.type not in ("CAMERA", "LIGHT")]
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name != "StudioFloor"]
    xs, ys, zs = [], [], []
    for o in meshes:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            xs.append(w.x); ys.append(w.y); zs.append(w.z)
    cx, cy, cz = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))

    pivot = bpy.data.objects.new("IntPivot", None)
    scene.collection.objects.link(pivot)
    sub = bpy.data.objects.new("IntOffset", None)
    scene.collection.objects.link(sub)
    sub.parent = pivot
    sub.location = (-cx, -cy, -cz)
    for o in top_roots:
        o.parent = sub
    pivot.location = (0.0, 0.0, 0.14)

    render_turntable_sequence(
        scene, pivot,
        cam_loc=(0.64, 0.48, 0.34), aim_pt=(0.0, 0.0, 0.14),
        lens_mm=65.0, fstop=8.0,
        yaw_start_deg=-24.0, yaw_end_deg=24.0,
        out_mp4=OUT_DIR / "turntable_01c_interceptor.mp4",
        hover_amp_m=0.004,
    )


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    only = argv[argv.index("--only") + 1] if "--only" in argv else None
    jobs = [
        ("carrier", render_carrier),
        ("jeep", render_jeep),
        ("drone", render_drone),
        ("interceptor", render_interceptor),
    ]
    for name, fn in jobs:
        if only and only != name:
            continue
        fn()


if __name__ == "__main__":
    main()
