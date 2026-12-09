"""Rig the Persian Prince to createHumanoidSkeleton() and export scenes/04-pop-dungeon/bundle/prince.hskin.

  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
      --python tools/build_pop_prince_blender.py [-- --source auto|meshy|fallback] [--max-tris N] [--preview DIR]

Source: scenes/04-pop-dungeon/assets/meshy_prince/ (tools/fetch_meshy_prince.py). If source.json says
"meshy" and prince.glb exists it is imported; otherwise a procedural prince is sculpted here (skin modifier
over an A-pose stick figure), so the pipeline never blocks.

Steps:
  1. Normalize: one welded mesh, facing +X (toes point forward), height 1.75 m, soles at Z = 0, centred on X/Y.
  2. Decimate to <= --max-tris triangles.
  3. Fit the source pose: arm / leg centre lines (PCA) give the A-pose limb joints; spine joints are the
     skeleton's own rest joints. Build a Blender armature on those joints (bone names = skeleton names)
     and compute automatic (bone heat) weights; vertices heat misses get inverse-distance weights.
  4. Keep 4 joints per vertex, quantize weights to uint8 summing to 255.
  5. Repose by linear blend skinning into the skeleton's rest pose (arms hanging at Y = ±0.19, legs at
     Y = ±0.10, identity rest rotations) — so the palette is the identity at rest — and re-ground.
  6. Export HSKN v1 (20 B header; 40 B vertices: pos, nrm, uv (v down), joints u8x4, weights unorm8x4;
     u32 CCW triangles), prince_{alb,nrm,orm}.jpg and prince_meta.json.

The skeleton is read from web/engine/anim_graph.js via node (single source of truth), never retyped here.
Normal map: tangent space with +G along +v (uv v pointing down the image), which is what
renderer_3d.js's screen-space TBN (B = dP/dv) expects. Meshy's maps already follow it (green correlates
with the downward albedo gradient), so they are copied unchanged.
"""
import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from fetch_meshy_prince import OUT as SRC, meshy_cache_problem  # noqa: E402 — stdlib-only, shared cache rule

BUNDLE = ROOT / "scenes/04-pop-dungeon/bundle"
HEIGHT = 1.75
TEX_SIZE = 2048
ARM_LEN = 0.30 + 0.27 + 0.19      # upperarm + forearm + hand (shoulder → fingertip) in the skeleton frame
ARM_CHAIN, LEG_CHAIN = ("upperarm", "forearm", "hand"), ("thigh", "shin", "foot")
LEAF_TAILS = {"head": (0, 0, 0.16), "hand": (0, 0, -0.19), "foot": (0.14, 0, -0.06)}   # tail offsets, rest frame


def log(msg):
    print(f"[prince] {msg}", flush=True)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="build_pop_prince_blender.py")
    ap.add_argument("--source", choices=("auto", "meshy", "fallback"), default="auto")
    ap.add_argument("--max-tris", type=int, default=18000)
    ap.add_argument("--preview", type=Path, help="also render rest + test-pose PNGs into this directory")
    return ap.parse_args(argv)


# ───────────────────────────── skeleton (from anim_graph.js) ─────────────────────────────

def load_skeleton():
    js = ("import { createHumanoidSkeleton } from './web/engine/anim_graph.js';"
          "console.log(JSON.stringify(createHumanoidSkeleton().bones.map(b => ({ name: b.name, parent: b.parent, restPos: b.restPos, restQuat: b.restQuat }))));")
    out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True)
    bones = json.loads(out.stdout)
    for b in bones:
        if any(abs(q - r) > 1e-12 for q, r in zip(b["restQuat"], (0, 0, 0, 1))):
            raise SystemExit(f"bone {b['name']} has a non-identity rest rotation; this rig assumes identity")
        p = np.array(b["restPos"], float)
        b["world"] = p + bones[b["parent"]]["world"] if b["parent"] >= 0 else p
    return bones


def base_name(name):
    return name[:-2] if name.endswith(("_l", "_r")) else name


def side_of(name):
    return 1 if name.endswith("_l") else -1 if name.endswith("_r") else 0


# ───────────────────────────── scene / mesh helpers ─────────────────────────────

def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mesh_coords(obj):
    co = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def set_coords(obj, co):
    obj.data.vertices.foreach_set("co", np.ascontiguousarray(co, dtype=np.float64).ravel())
    obj.data.update()


def activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def tri_count(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def weld_and_clean(obj):
    """Weld coincident vertices (UV seams stay in the per-loop UVs), drop loose geometry, smooth-shade."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    if obj.data.has_custom_normals:
        activate(obj)
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    obj.data.shade_smooth()


def import_meshy(glb):
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"{glb.name} has no mesh")
    for o in bpy.context.scene.objects:
        o.select_set(o in meshes)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in [o for o in bpy.context.scene.objects if o is not obj]:
        bpy.data.objects.remove(o, do_unlink=True)
    obj.name = "prince"
    return obj


# ───────────────────────────── procedural fallback prince ─────────────────────────────

# Palette cells (8×8 grid of 32 px in a 256² atlas): name → sRGB albedo, roughness.
PALETTE = {
    "skin": ((0.78, 0.56, 0.42), 0.55), "hair": ((0.10, 0.07, 0.05), 0.6), "band": ((0.62, 0.08, 0.10), 0.7),
    "tunic": ((0.92, 0.90, 0.85), 0.8), "vest": ((0.83, 0.79, 0.70), 0.75), "sash": ((0.66, 0.06, 0.09), 0.45),
    "trousers": ((0.88, 0.84, 0.74), 0.85), "boots": ((0.36, 0.22, 0.12), 0.5),
}
CELLS = {name: i for i, name in enumerate(PALETTE)}


def cell_uv(name):
    i = CELLS[name]
    return ((i % 8) + 0.5) / 8, ((i // 8) + 0.5) / 8     # glTF-style (v down); Blender stores 1 − v


def sculpt_fallback():
    """A-pose stick figure (facing +X, left = +Y) → skin modifier → subsurf. Returns the mesh object."""
    s40, c40 = math.sin(math.radians(40)), math.cos(math.radians(40))
    nodes, edges = [], []

    def node(p, rx, ry=None, parent=None):
        nodes.append((p, rx, ry if ry is not None else rx))
        if parent is not None:
            edges.append((parent, len(nodes) - 1))
        return len(nodes) - 1

    hips = node((0, 0, 0.95), 0.12, 0.16)
    waist = node((0, 0, 1.08), 0.105, 0.14, hips)
    chest = node((0, 0, 1.30), 0.12, 0.17, waist)
    neck = node((0.0, 0, 1.47), 0.055, 0.055, chest)
    jaw = node((0.01, 0, 1.56), 0.07, 0.065, neck)
    skull = node((0.0, 0, 1.65), 0.10, 0.085, jaw)
    node((-0.01, 0, 1.70), 0.06, 0.055, skull)
    for s in (1, -1):
        sh = node((0, 0.19 * s, 1.43), 0.055, 0.055, chest)
        d = np.array((0, s * s40, -c40))
        base = np.array((0, 0.19 * s, 1.43))
        el = node(tuple(base + d * 0.30), 0.045, 0.045, sh)
        wr = node(tuple(base + d * 0.57), 0.032, 0.032, el)
        node(tuple(base + d * 0.74), 0.022, 0.042, wr)
        hp = node((0, 0.10 * s, 0.86), 0.085, 0.085, hips)
        kn = node((0.0, 0.115 * s, 0.47), 0.072, 0.072, hp)
        an = node((0.0, 0.125 * s, 0.10), 0.052, 0.052, kn)
        node((0.15, 0.125 * s, 0.035), 0.045, 0.04, an)
    me = bpy.data.meshes.new("prince")
    me.from_pydata([n[0] for n in nodes], edges, [])
    obj = bpy.data.objects.new("prince", me)
    bpy.context.scene.collection.objects.link(obj)
    skin = obj.modifiers.new("skin", "SKIN")
    skin.use_smooth_shade = True
    for i, (_, rx, ry) in enumerate(nodes):
        me.skin_vertices[0].data[i].radius = (rx, ry)
    me.skin_vertices[0].data[hips].use_root = True
    sub = obj.modifiers.new("sub", "SUBSURF")
    sub.levels = 3
    activate(obj)
    for m in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    weld_and_clean(obj)
    paint_fallback_uvs(obj)
    return obj


def fallback_region(p):
    x, y, z = p
    if abs(y) > 0.21 and z > 0.8:                                       # arms
        return "skin" if math.hypot(abs(y) - 0.19, z - 1.43) > 0.52 else "tunic"
    if z > 1.49:
        if 1.655 < z < 1.69 and x > -0.12:
            return "band"
        return "hair" if z > 1.69 or (x < -0.02 and z > 1.56) else "skin"
    if z > 1.45:
        return "skin"
    if z > 1.02:
        return "vest" if (x < 0 or abs(y) > 0.075) else "tunic"
    if z > 0.88:
        return "sash"
    return "trousers" if z > 0.30 else "boots"


def paint_fallback_uvs(obj):
    me = obj.data
    uv = me.uv_layers.new(name="UVMap")
    co = mesh_coords(obj)
    vidx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", vidx)
    region_uv = np.array([cell_uv(fallback_region(p)) for p in co])
    luv = region_uv[vidx]
    luv[:, 1] = 1.0 - luv[:, 1]
    uv.data.foreach_set("uv", luv.ravel())


def fallback_textures():
    """256² palette atlas (sRGB albedo with a little grain), flat normal map, ORM = (1, roughness, 0)."""
    rng = np.random.default_rng(7)
    alb = np.zeros((256, 256, 3)); orm = np.zeros((256, 256, 3)); orm[..., 0] = 1.0
    for name, (rgb, rough) in PALETTE.items():
        i = CELLS[name]
        r0, c0 = (i // 8) * 32, (i % 8) * 32
        alb[r0:r0 + 32, c0:c0 + 32] = rgb
        orm[r0:r0 + 32, c0:c0 + 32, 1] = rough
    alb = np.clip(alb * (1 + rng.normal(0, 0.03, (256, 256, 1))), 0, 1)
    nrm = np.broadcast_to(np.array((0.5, 0.5, 1.0)), (256, 256, 3)).copy()
    return alb, nrm, orm


# ───────────────────────────── textures ─────────────────────────────

def load_image(path):
    """Image file → float array (H, W, C), row 0 = top of the image (Blender stores bottom-up)."""
    img = bpy.data.images.load(str(path))
    img.colorspace_settings.name = "Non-Color"          # raw values, no transforms
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1, :, :3]


def resize(a, size):
    h, w = a.shape[:2]
    if h == size and w == size:
        return a
    if h % size == 0 and w % size == 0 and h // size == w // size:     # box-filter downsample
        f = h // size
        return a.reshape(size, f, size, f, -1).mean(axis=(1, 3))
    ys = np.clip((np.arange(size) + 0.5) * h / size, 0, h - 1).astype(int)
    xs = np.clip((np.arange(size) + 0.5) * w / size, 0, w - 1).astype(int)
    return a[ys][:, xs]


def save_jpg(a, path, quality=92):
    h, w = a.shape[:2]
    img = bpy.data.images.new(path.stem, w, h, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(a, 0, 1)
    img.pixels.foreach_set(rgba[::-1].ravel())
    img.filepath_raw = str(path)
    img.file_format = "JPEG"
    img.save(filepath=str(path), quality=quality)
    bpy.data.images.remove(img)


def meshy_textures(info):
    maps = info.get("maps", {})
    if "base_color" not in maps:
        raise RuntimeError("Meshy refine returned no base_color map")
    alb = resize(load_image(SRC / maps["base_color"]), TEX_SIZE)
    if "normal" in maps:
        nrm = resize(load_image(SRC / maps["normal"]), TEX_SIZE)   # already +G along +v: no channel flips
    else:
        nrm = np.broadcast_to(np.array((0.5, 0.5, 1.0)), alb.shape).copy()
    orm = np.ones_like(alb)
    orm[..., 1] = resize(load_image(SRC / maps["roughness"]), TEX_SIZE)[..., 0] if "roughness" in maps else 0.8
    orm[..., 2] = resize(load_image(SRC / maps["metallic"]), TEX_SIZE)[..., 0] if "metallic" in maps else 0.0
    return alb, nrm, orm


# ───────────────────────────── normalization ─────────────────────────────

def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def normalize(obj):
    """Scale to HEIGHT, face +X (toes forward), soles at Z = 0, torso centred on X = Y = 0."""
    co = mesh_coords(obj)
    co -= [0, 0, co[:, 2].min()]
    co *= HEIGHT / co[:, 2].max()
    # Forward = from the shin columns toward the toes, snapped to the nearest horizontal axis.
    feet, shins = co[co[:, 2] < 0.05], co[(co[:, 2] > 0.14) & (co[:, 2] < 0.30)]
    fwd = feet[:, :2].mean(0) - shins[:, :2].mean(0)
    if np.hypot(*fwd) < 0.01:
        fwd = np.array([0.0, -1.0])                      # glTF +Z front → Blender −Y
        log("toe direction ambiguous; assuming the glTF convention (front = −Y)")
    heading = round(math.degrees(math.atan2(fwd[1], fwd[0])) / 90) * 90
    co = co @ rot_z(-heading).T
    torso = co[(co[:, 2] > 0.95) & (co[:, 2] < 1.30)]
    centre = (torso[:, :2].min(0) + torso[:, :2].max(0)) / 2
    co -= [centre[0], centre[1], 0]
    set_coords(obj, co)
    log(f"normalized: turned {-heading:+d}° about Z to face +X, height {HEIGHT} m")
    return {"turn_deg": -heading}


def decimate(obj, max_tris):
    n = tri_count(obj)
    if n <= max_tris:
        return n
    activate(obj)
    mod = obj.modifiers.new("decimate", "DECIMATE")
    mod.ratio = max_tris / n * 0.98
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    weld_and_clean(obj)
    log(f"decimated {n} → {tri_count(obj)} triangles")
    return tri_count(obj)


# ───────────────────────────── source pose fit & weights ─────────────────────────────

def principal_axis(pts):
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return c, vt[0]


def rotation_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def fit_limb(co, mask, pivot_axis, pivot_value, target_dir, sign_check):
    """Centre line of the masked vertices; pivot = where the line crosses pivot_axis == pivot_value."""
    pts = co[mask]
    if len(pts) < 40:
        return None
    c, d = principal_axis(pts)
    if not sign_check(d):
        d = -d
    if abs(d[pivot_axis]) < 1e-3:
        return None
    pivot = c + d * ((pivot_value - c[pivot_axis]) / d[pivot_axis])
    return pivot, d, float(np.degrees(np.arccos(np.clip(d @ target_dir, -1, 1))))


def fit_source_pose(co, bones):
    """Source joint positions for the A-pose mesh plus per-chain affine maps into the rest pose.
    Returns (src_joints {name: xyz}, src_tails {name: xyz}, chain_affines {name: (M, p_src, p_dst)}, report)."""
    W = {b["name"]: b["world"] for b in bones}
    src = {name: w.copy() for name, w in W.items()}
    affines, report = {}, {}
    down = np.array([0.0, 0.0, -1.0])
    for sfx, s in (("_l", 1), ("_r", -1)):
        # Arms: vertices well outside the torso and above the hips.
        up = W["upperarm" + sfx]
        arm = fit_limb(co, (s * co[:, 1] > 0.30) & (co[:, 2] > 0.70), 1, up[1], down, lambda d: s * d[1] > 0)
        if arm and arm[2] > 8:
            p, d, ang = arm
            sel = (s * co[:, 1] > 0.30) & (co[:, 2] > 0.70)
            k = float(((co[sel] - p) @ d).max()) / ARM_LEN
            src["upperarm" + sfx], src["forearm" + sfx], src["hand" + sfx] = p, p + d * 0.30 * k, p + d * 0.57 * k
            M = rotation_between(d, down) @ (np.eye(3) + (1 / k - 1) * np.outer(d, d))
            affines["arm" + sfx] = (M, p, up)
            report["arm" + sfx] = {"angle_from_down_deg": round(ang, 1), "length_scale": round(1 / k, 3)}
        # Legs: one column per side between the boots and the crotch.
        th, ft = W["thigh" + sfx], W["foot" + sfx]
        sel = (s * co[:, 1] > 0.02) & (s * co[:, 1] < 0.35) & (co[:, 2] > 0.15) & (co[:, 2] < 0.70)
        leg = fit_limb(co, sel, 2, th[2], down, lambda d: d[2] < 0)
        if leg and leg[2] > 1:
            p, d, ang = leg
            k = ((ft[2] - p[2]) / d[2]) / np.linalg.norm(ft - th)   # source ankle sits at the rest ankle height
            src["thigh" + sfx], src["shin" + sfx], src["foot" + sfx] = p, p + d * 0.44 * k, p + d * np.linalg.norm(ft - th) * k
            M = rotation_between(d, down) @ (np.eye(3) + (1 / k - 1) * np.outer(d, d))
            affines["leg" + sfx] = (M, p, th)
            report["leg" + sfx] = {"angle_from_down_deg": round(ang, 1), "length_scale": round(1 / k, 3)}
    tails = {}
    for b in bones:
        kids = [c for c in bones if c["parent"] == bones.index(b) and side_of(c["name"]) == side_of(b["name"])]
        if kids and base_name(b["name"]) != "hips":
            tails[b["name"]] = src[kids[0]["name"]]
        elif b["name"] == "hips":
            tails[b["name"]] = src["spine"]
        else:   # leaf: rotate the rest-frame tail offset like its chain
            off = np.array(LEAF_TAILS[base_name(b["name"])], float) * [1, side_of(b["name"]) or 1, 1]
            chain = ("arm" if base_name(b["name"]) == "hand" else "leg") + b["name"][-2:]
            if chain in affines:
                off = np.linalg.solve(affines[chain][0], off)
            tails[b["name"]] = src[b["name"]] + off
    return src, tails, affines, report


def build_armature(name, heads, tails, bones):
    arm = bpy.data.armatures.new(name)
    rig = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(rig)
    activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = []
    for b in bones:
        eb = arm.edit_bones.new(b["name"])
        eb.head, eb.tail = Vector(heads[b["name"]]), Vector(tails[b["name"]])
        eb.roll = 0.0
        ebs.append(eb)
    for b, eb in zip(bones, ebs):
        if b["parent"] >= 0:
            eb.parent = ebs[b["parent"]]
    bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def point_segment_dist(co, a, b):
    ab = b - a
    t = np.clip(((co - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(co - (a + t[:, None] * ab), axis=1)


def skin_weights(obj, bones, heads, tails):
    """Bone-heat weights from Blender (fallback: inverse-distance for any vertex heat leaves empty)."""
    rig = build_armature("src_rig", heads, tails, bones)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    nv, nb = len(obj.data.vertices), len(bones)
    W = np.zeros((nv, nb))
    gidx = {g.index: next((i for i, b in enumerate(bones) if b["name"] == g.name), -1) for g in obj.vertex_groups}
    for v in obj.data.vertices:
        for g in v.groups:
            if gidx.get(g.group, -1) >= 0:
                W[v.index, gidx[g.group]] = g.weight
    empty = W.sum(1) < 1e-6
    if empty.any():
        co = mesh_coords(obj)[empty]
        d = np.stack([point_segment_dist(co, heads[b["name"]], tails[b["name"]]) for b in bones], 1)
        W[empty] = 1.0 / np.maximum(d, 1e-3) ** 4
    log(f"weights: bone heat on {nv - empty.sum()}/{nv} vertices, inverse-distance on {empty.sum()}")
    obj.parent = None
    obj.modifiers.clear()
    obj.vertex_groups.clear()
    bpy.data.objects.remove(rig, do_unlink=True)
    return W, int(empty.sum())


def quantize_weights(W):
    """Top-4 joints per vertex, uint8 weights summing to exactly 255 (largest remainder), sorted heavy first."""
    joints = np.argsort(-W, axis=1)[:, :4]
    w = np.take_along_axis(W, joints, 1)
    w[w < 0.01 * w[:, :1]] = 0
    w /= w.sum(1, keepdims=True)
    q = np.floor(w * 255).astype(np.int32)
    rem = 255 - q.sum(1)
    frac_order = np.argsort(-(w * 255 - q), axis=1)
    for k in range(4):
        q[np.arange(len(q)), frac_order[:, k]] += (rem > k)
    order = np.argsort(-q, axis=1, kind="stable")
    q, joints = np.take_along_axis(q, order, 1), np.take_along_axis(joints, order, 1)
    joints[q == 0] = 0
    return joints.astype(np.uint8), q.astype(np.uint8)


def repose(co, bones, joints, weights, affines):
    """Linear blend skinning with per-bone affine maps (identity outside the arm / leg chains)."""
    nb = len(bones)
    mats, offs = np.tile(np.eye(3), (nb, 1, 1)), np.zeros((nb, 3))
    for i, b in enumerate(bones):
        base = base_name(b["name"])
        chain = ("arm" if base in ARM_CHAIN else "leg" if base in LEG_CHAIN else None)
        if chain and chain + b["name"][-2:] in affines:
            M, p, dst = affines[chain + b["name"][-2:]]
            mats[i], offs[i] = M, dst - M @ p
    w = weights.astype(np.float64) / 255.0
    out = np.zeros_like(co)
    for k in range(4):
        j = joints[:, k]
        out += w[:, k:k + 1] * (np.einsum("nij,nj->ni", mats[j], co) + offs[j])
    return out


# ───────────────────────────── export ─────────────────────────────

HSKIN_VERT = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3), ("uv", "<f4", 2), ("j", "u1", 4), ("w", "u1", 4)])
assert HSKIN_VERT.itemsize == 40


def export_hskin(obj, joints, weights, n_bones, path):
    me = obj.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri_loops = np.empty(nt * 3, np.int32)
    me.loop_triangles.foreach_get("loops", tri_loops)
    loop_v = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_v)
    loop_uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", loop_uv)
    loop_uv = loop_uv.reshape(-1, 2)
    vn = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("normal", vn)
    vn = vn.reshape(-1, 3)
    co = mesh_coords(obj)
    # One output vertex per (mesh vertex, uv) corner combination.
    v, uv = loop_v[tri_loops], loop_uv[tri_loops]
    key = np.column_stack([v.astype(np.int64), np.round(uv * 1e6).astype(np.int64)])
    uniq, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    src_v, src_uv = uniq[:, 0], uv[first]
    out = np.zeros(len(uniq), HSKIN_VERT)
    out["pos"], out["nrm"] = co[src_v], vn[src_v]
    out["uv"] = np.column_stack([src_uv[:, 0], 1.0 - src_uv[:, 1]])     # Blender v up → texture v down
    out["j"], out["w"] = joints[src_v], weights[src_v]
    idx = inverse.reshape(-1).astype("<u4")
    with open(path, "wb") as f:
        f.write(b"HSKN" + struct.pack("<IIII", 1, len(out), nt, n_bones))
        f.write(out.tobytes())
        f.write(idx.tobytes())
    return len(out), nt


# ───────────────────────────── preview ─────────────────────────────

def render_preview(obj, bones, joints, weights, alb_path, out_dir):
    """Rest pose (front / side) and a test pose through a Blender armature carrying the exported weights."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "TEXTURE"
    scene.render.resolution_x, scene.render.resolution_y = 640, 900
    scene.view_settings.view_transform = "Standard"
    mat = bpy.data.materials.new("prince")
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(alb_path))
    mat.node_tree.nodes.active = tex
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    heads = {b["name"]: b["world"] for b in bones}
    tails = {}
    for b in bones:
        kids = [c for c in bones if c["parent"] == bones.index(b) and side_of(c["name"]) == side_of(b["name"])]
        tails[b["name"]] = heads["spine"] if b["name"] == "hips" else heads[kids[0]["name"]] if kids else \
            heads[b["name"]] + np.array(LEAF_TAILS[base_name(b["name"])]) * [1, side_of(b["name"]) or 1, 1]
    rig = build_armature("rest_rig", heads, tails, bones)
    for i, b in enumerate(bones):
        g = obj.vertex_groups.new(name=b["name"])
        for k in range(4):
            sel = np.nonzero((joints[:, k] == i) & (weights[:, k] > 0))[0]
            for vi in sel:
                g.add([int(vi)], weights[vi, k] / 255.0, "ADD")
    mod = obj.modifiers.new("arm", "ARMATURE")
    mod.object = rig
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.lens = 85

    def shot(name, eye):
        cam.location = Vector(eye)
        cam.rotation_euler = (Vector((0, 0, 0.9)) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir / f"{name}.png")
        bpy.ops.render.render(write_still=True)

    shot("rest_front", (5.0, 0, 0.9))
    shot("rest_side", (0, -5.0, 0.9))
    pb = rig.pose.bones
    for name, axis, deg in (("upperarm_l", "X", 80), ("forearm_l", "X", 70), ("upperarm_r", "Z", -35),
                            ("thigh_l", "X", 60), ("shin_l", "X", -90), ("spine", "X", 10)):
        pb[name].rotation_mode = "XYZ"
        setattr(pb[name].rotation_euler, axis.lower(), math.radians(deg))
    shot("pose_front", (4.0, -2.5, 1.0))
    log(f"preview renders → {out_dir}")


# ───────────────────────────── main ─────────────────────────────

def main():
    args = parse_args()
    reset_scene()
    bones = load_skeleton()
    assert len(bones) == 19, f"expected 19 bones, got {len(bones)}"

    info = json.loads((SRC / "source.json").read_text()) if (SRC / "source.json").is_file() else {"source": "fallback", "reason": "no source.json (fetch_meshy_prince.py not run)"}
    problem = meshy_cache_problem(info)
    if args.source == "meshy" and problem:
        raise SystemExit(f"--source meshy but the Meshy cache is unusable ({problem}) — run tools/fetch_meshy_prince.py")
    use_meshy = args.source != "fallback" and problem is None
    if args.source == "auto" and info.get("source") == "meshy" and problem:
        log(f"Meshy cache incomplete ({problem}); using the sculpted fallback")
        info = {"source": "fallback", "reason": f"incomplete Meshy cache: {problem}"}
    if use_meshy:
        obj = import_meshy(SRC / info.get("glb", "prince.glb"))
        weld_and_clean(obj)
        textures = meshy_textures(info)
        source = {"kind": "meshy", "preview_task": info.get("preview_task"), "refine_task": info.get("refine_task"),
                  "prompt": info.get("prompt"), "texture_prompt": info.get("texture_prompt")}
    else:
        obj = sculpt_fallback()
        textures = fallback_textures()
        source = {"kind": "fallback", "reason": info.get("reason") if info.get("source") != "meshy" else f"--source {args.source}"}
    log(f"source: {source['kind']} ({tri_count(obj)} triangles in)")

    norm = normalize(obj)
    decimate(obj, args.max_tris)
    co = mesh_coords(obj)
    src_heads, src_tails, affines, fit_report = fit_source_pose(co, bones)
    log(f"source pose fit: {json.dumps(fit_report)}")
    W, n_fallback_w = skin_weights(obj, bones, src_heads, src_tails)
    joints, weights = quantize_weights(W)

    rest = repose(co, bones, joints, weights, affines)
    ground = float(rest[:, 2].min())
    rest[:, 2] -= ground
    set_coords(obj, rest)
    log(f"reposed to the skeleton rest pose (re-grounded by {ground * 1000:+.1f} mm)")

    BUNDLE.mkdir(parents=True, exist_ok=True)
    nv, nt = export_hskin(obj, joints, weights, len(bones), BUNDLE / "prince.hskin")
    alb, nrm, orm = textures
    for tag, img in (("alb", alb), ("nrm", nrm), ("orm", orm)):
        save_jpg(img, BUNDLE / f"prince_{tag}.jpg")
    lo, hi = rest.min(0), rest.max(0)
    meta = {
        "format": "HSKN v1: 20 B header (magic, version, nv, nt, nBones), 40 B vertices "
                  "(pos f32x3, nrm f32x3, uv f32x2 v-down, joints u8x4, weights unorm8x4 summing to 255), u32 CCW triangles",
        "files": {"mesh": "prince.hskin", "albedo": "prince_alb.jpg", "normal": "prince_nrm.jpg", "orm": "prince_orm.jpg"},
        "textures": {"albedo": "sRGB", "normal": "tangent space, +R = +u, +G = +v (uv v points down the image)",
                     "orm": "R occlusion, G roughness, B metallic (linear)", "size": int(alb.shape[0])},
        "source": source,
        "stats": {"vertices": nv, "triangles": nt, "height_m": round(float(hi[2] - lo[2]), 4),
                  "bounds_min": [round(float(x), 4) for x in lo], "bounds_max": [round(float(x), 4) for x in hi],
                  "inverse_distance_weighted_vertices": n_fallback_w},
        "frame": "meters, Z up, character faces +X, left = +Y, soles at Z = 0, rest = createHumanoidSkeleton() rest (identity rotations)",
        "normalization": {"turn_deg_about_z": norm["turn_deg"], "height_m": HEIGHT, "source_pose_fit": fit_report},
        "skeleton": {"source": "web/engine/anim_graph.js createHumanoidSkeleton()", "bones": [
            {"name": b["name"], "parent": b["parent"], "restPos": b["restPos"],
             "restWorld": [round(float(x), 6) for x in b["world"]]} for b in bones]},
        "generator": {"script": "tools/build_pop_prince_blender.py", "blender": bpy.app.version_string},
    }
    (BUNDLE / "prince_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log(f"wrote prince.hskin: {nv} vertices, {nt} triangles, {len(bones)} bones; height {hi[2] - lo[2]:.4f} m")
    if args.preview:
        render_preview(obj, bones, joints, weights, BUNDLE / "prince_alb.jpg", args.preview)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
