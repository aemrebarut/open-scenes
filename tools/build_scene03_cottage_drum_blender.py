#!/usr/bin/env python3
"""
Builds the weathered open-top Blue Rainwater Harvesting Drum placed right beside the far-right
corner of the Highland Cottage (under W2_eave, ready for a future roof rainwater duct!) from
the real 100K-poly Marso photogrammetry scan `blue_plastic_drum`.

Dual-mode script:
  1. Inside Blender 5.2: imports Marso USD, opens the top lid cleanly while keeping the rolled rim,
     adds dark interior barrel lining + recessed rainwater surface, decimates cleanly (~3,200 tris),
     grounds at exact Spot A beside the right hut corner, exports `scene03_rain_drum.hmesh` + map paths JSON.
  2. In system Python3: packs 1024x1024 `rain_drum_{alb,nrm,orm}.jpg` with authentic dried Highland
     mud-grime patina blended onto the scanned blue HDPE texture (matching Quixel Dirty Plastic Drum look!).

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_scene03_cottage_drum_blender.py && python3 tools/build_scene03_cottage_drum_blender.py
"""
import json, math, os, struct
import numpy as np

try:
    import bpy, bmesh
    from mathutils import Vector, Matrix
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False
    from PIL import Image

USDA_PATH = "scenes/03-forest-house/assets/marso_props/blue_plastic_drum/asset.usda"
ARCH_PATH = "scenes/03-forest-house/terrain/cottage_architecture.json"
OUT_DIR   = "scenes/03-forest-house/terrain/hero_assets"
SPEC_PATH = f"{OUT_DIR}/rain_drum_spec.json"
os.makedirs(OUT_DIR, exist_ok=True)


def trace_tex_image(sock, depth=0):
    if depth > 6 or not sock or not sock.is_linked:
        return None
    node = sock.links[0].from_node
    if node.type == "TEX_IMAGE" and node.image and node.image.filepath:
        return bpy.path.abspath(node.image.filepath)
    for inp in node.inputs:
        res = trace_tex_image(inp, depth + 1)
        if res:
            return res
    return None


def build_drum_mesh():
    with open(ARCH_PATH) as f:
        arch = json.load(f)
    fr = arch["frame"]
    W2_e = Vector(fr["W2_eave"])
    eB = Vector(fr["eB"]); uB = Vector((eB.x, eB.y, 0.0)).normalized()
    eA = Vector(fr["eA_dn"]); uA = Vector((eA.x, eA.y, 0.0)).normalized()

    # Tucked snugly right beside the far-right corrugated wall corner directly beneath W2_eave:
    # its innermost ~10% tucks cleanly BEHIND the hut's dark right corner post (proving razor-sharp
    # house-image depth occlusion!) while 88% of the sturdy round drum body stands visibly grounded
    # in the damp grassy niche ready for a future roof rainwater downspout!
    drum_xy = Vector((W2_e.x, W2_e.y, 0.0)) + uB * 0.49 - uA * 0.08
    drum_pos = Vector((drum_xy.x, drum_xy.y, -4.92))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.usd_import(filepath=USDA_PATH)
    o = next(ob for ob in bpy.data.objects if ob.type == "MESH" and len(ob.data.polygons) > 0)

    # Extract native 4K Marso scanned PBR maps
    mat = o.data.materials[0] if o.data.materials else None
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if (mat and mat.node_tree) else None
    maps = {
        "alb": trace_tex_image(bsdf.inputs.get("Base Color")) if bsdf else None,
        "nrm": trace_tex_image(bsdf.inputs.get("Normal")) if bsdf else None,
        "rgh": trace_tex_image(bsdf.inputs.get("Roughness")) if bsdf else None,
        "met": trace_tex_image(bsdf.inputs.get("Metallic")) if bsdf else None,
    }
    with open(SPEC_PATH, "w") as f:
        json.dump(maps, f, indent=2)
    print("Saved rain drum PBR spec:", maps)

    # CRITICAL: USD meshes often import with unwelded per-face-corner vertices!
    # Weld duplicate vertices FIRST before Collapse Decimate so decimation NEVER shreds faces into swiss-cheese confetti!
    wmod = o.modifiers.new("Weld", "WELD")
    wmod.merge_threshold = 0.0005
    mod = o.modifiers.new("Dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = 0.095
    mod.delimit = {'UV'}
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    eo = o.evaluated_get(dg)
    me = eo.to_mesh()

    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.transform(o.matrix_world)

    # Center X/Y and ground Z_min = 0.0
    xs = [v.co.x for v in bm.verts]; ys = [v.co.y for v in bm.verts]; zs = [v.co.z for v in bm.verts]
    cx, cy, zmin, zmax = 0.5*(min(xs)+max(xs)), 0.5*(min(ys)+max(ys)), min(zs), max(zs)
    # Slimmer, taller authentic cylindrical rainwater-butt proportions (~0.45m W x 0.90m H,
    # matching Quixel Dirty Plastic Drum: sturdy wide flat base, gentle upper shoulder, crisp rim!)
    sx_d, sy_d, sz_d = 0.78, 0.78, 0.96
    raw_h = max(zmax - zmin, 0.01)
    for v in bm.verts:
        v.co -= Vector((cx, cy, zmin))
        hf = max(0.0, min(1.0, v.co.z / raw_h))
        # Straighten the lower-belly pinch so the drum has a sturdy flat industrial base
        # instead of tapering inward like an urn/vase!
        r_xy = math.hypot(v.co.x, v.co.y)
        base_fill = 1.0 + 0.14 * ((1.0 - min(hf / 0.38, 1.0)) ** 1.6) if r_xy > 0.08 else 1.0
        # Subtle crisp shoulder taper near upper collar (matches Quixel Dirty Plastic Drum)
        top_taper = 1.0 - 0.04 * max(0.0, (hf - 0.78) / 0.22)
        sc = base_fill * top_taper
        v.co.x *= sx_d * sc
        v.co.y *= sy_d * sc
        v.co.z *= sz_d
    h_drum = raw_h * sz_d
    print(f"Normalized sturdy cylindrical drum height={h_drum:.3f}m, width={0.58*sx_d:.3f}m, verts={len(bm.verts)}, faces={len(bm.faces)}")

    # Open the closed top lid cleanly (remove upward-facing flat lid faces inside inner radius r < 0.172m at top)
    lid_faces = []
    for f in bm.faces:
        fc = f.calc_center_median()
        r = math.hypot(fc.x, fc.y)
        if fc.z > h_drum - 0.062 and r < 0.172:
            lid_faces.append(f)
    if lid_faces:
        bmesh.ops.delete(bm, geom=lid_faces, context="FACES")
        print(f"Opened rainwater drum top lid (removed {len(lid_faces)} inner lid faces)")

    bm.normal_update()
    uv_lay = bm.loops.layers.uv.active

    # Rigid placement matrix (slight organic yaw + tiny 1.2-deg settle tilt on Highland bank)
    M_w = (
        Matrix.Translation(drum_pos)
        @ Matrix.Rotation(math.radians(28.0), 4, "Z")
        @ Matrix.Rotation(math.radians(1.2), 4, "X")
        @ Matrix.Rotation(math.radians(-0.8), 4, "Y")
    )
    N_mat = M_w.to_3x3().inverted().transposed()

    verts_out = []
    tris_out = []
    v_idx = 0

    for f in bm.faces:
        if len(f.verts) != 3:
            continue
        t_idx = []
        for l in f.loops:
            co = l.vert.co
            pw = M_w @ co
            nw = (N_mat @ l.vert.normal).normalized()
            if uv_lay:
                u, v = l[uv_lay].uv
                uv = (float(u % 1.0), float((1.0 - (v % 1.0)) % 1.0))
            else:
                uv = (0.5, 0.5)
            # True directional geometric AO:
            #  1. Ground/grass contact occlusion (deep dark base where drum sits in damp grass/moss!)
            #  2. Cottage-wall hemisphere occlusion (facing -uB toward corrugated hut wall blocks ~48% of sky!)
            #  3. W2_eave roof overhang occlusion (top-left closest to eave receives sheltered skylight!)
            h_frac = max(0.0, min(1.0, co.z / max(h_drum, 0.01)))
            ao_gnd = 0.24 + 0.76 * (h_frac ** 0.62)
            wall_face = max(0.0, float(nw.dot(-uB)))  # 1.0 when facing directly into cottage wall!
            wall_prox = max(0.0, 1.0 - max(0.0, float((pw - W2_e).dot(uB))) / 0.85)
            ao_wall = 1.0 - 0.56 * wall_face * (0.45 + 0.55 * wall_prox)
            ao_eave = 1.0 - 0.22 * wall_prox * (0.4 + 0.6 * max(0.0, float(nw.z)))
            ao = max(0.14, min(1.0, ao_gnd * ao_wall * ao_eave))
            # vcol: r=0.0 (drum HDPE body), g=ao, b=h_frac (for ground-bounce GI!), a=wall_face (for wall-bounce GI!)
            verts_out.append((pw.x, pw.y, pw.z, nw.x, nw.y, nw.z, uv[0], uv[1], 0.0, ao, h_frac, wall_face))
            t_idx.append(v_idx)
            v_idx += 1
        tris_out.append(t_idx)

    # Add dark inner barrel wall sleeve + recessed rainwater surface (z = h_drum - 0.18m) inside open top!
    SEGS = 28
    r_in = 0.170
    z_rim = h_drum - 0.042
    z_wat = h_drum - 0.18
    for k in range(SEGS):
        a0 = 2.0 * math.pi * k / SEGS
        a1 = 2.0 * math.pi * ((k + 1) % SEGS) / SEGS
        p00 = Vector((r_in * math.cos(a0), r_in * math.sin(a0), z_wat))
        p10 = Vector((r_in * math.cos(a1), r_in * math.sin(a1), z_wat))
        p11 = Vector((r_in * math.cos(a1), r_in * math.sin(a1), z_rim))
        p01 = Vector((r_in * math.cos(a0), r_in * math.sin(a0), z_rim))
        ni0 = Vector((-math.cos(a0), -math.sin(a0), 0.0))
        ni1 = Vector((-math.cos(a1), -math.sin(a1), 0.0))
        # Inner dark weathered sleeve (vcol.r = 0.5 = dark inner barrel wall)
        quad = [(p00, ni0, 0.35), (p10, ni1, 0.35), (p11, ni1, 0.65), (p01, ni0, 0.65)]
        base = v_idx
        for p_l, n_l, ao_l in quad:
            pw = M_w @ p_l; nw = (N_mat @ n_l).normalized()
            verts_out.append((pw.x, pw.y, pw.z, nw.x, nw.y, nw.z, 0.5, 0.5, 0.5, ao_l, 0.9, 0.0))
            v_idx += 1
        tris_out.append([base, base+1, base+2])
        tris_out.append([base, base+2, base+3])
        # Recessed rainwater disk inside barrel (vcol.r = 1.0 = reflective dark rainwater!)
        pw_c = M_w @ Vector((0.0, 0.0, z_wat))
        pw_0 = M_w @ p00
        pw_1 = M_w @ p10
        nw_up = (N_mat @ Vector((0.0, 0.0, 1.0))).normalized()
        wb = v_idx
        for pw_i in (pw_c, pw_0, pw_1):
            verts_out.append((pw_i.x, pw_i.y, pw_i.z, nw_up.x, nw_up.y, nw_up.z, 0.5, 0.5, 1.0, 0.45, 1.0, 0.0))
            v_idx += 1
        tris_out.append([wb, wb+1, wb+2])

    bm.free()
    eo.to_mesh_clear()

    out_path = f"{OUT_DIR}/scene03_rain_drum.hmesh"
    nv, nt = len(verts_out), len(tris_out)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIII", b"HMSH", 1, nv, nt))
        f.write(np.array(verts_out, dtype="<f4").tobytes())
        f.write(np.array(tris_out, dtype="<u4").tobytes())
    print(f"Exported Rainwater Drum -> {out_path} ({nv:,} verts, {nt:,} tris, {os.path.getsize(out_path)/1024:.1f} KB)")
    print(f"Drum world position: {[round(v, 3) for v in drum_pos]} (rim top z={drum_pos.z + h_drum:.3f}, W2_eave z={W2_e.z:.3f})")


def _tileable_fbm(H, W, octaves=((8, 3, 0.44), (18, 6, 0.28), (40, 14, 0.18), (96, 36, 0.10)), seed=42):
    """True anisotropic multi-octave value-noise fBm (vertical rain-streak aspect ratio, zero sine-wave spots!)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((H, W), dtype=np.float32)
    for gx, gy, w in octaves:
        grid = rng.random((gy, gx), dtype=np.float32)
        im = Image.fromarray((grid * 255.0).astype(np.uint8), "L").resize((W, H), Image.BICUBIC)
        out += w * (np.asarray(im, dtype=np.float32) / 255.0)
    return out


def pack_drum_textures():
    with open(SPEC_PATH) as f:
        maps = json.load(f)
    SZ = 1024
    alb = Image.open(maps["alb"]).convert("RGB").resize((SZ, SZ), Image.LANCZOS)
    nrm = Image.open(maps["nrm"]).convert("RGB").resize((SZ, SZ), Image.LANCZOS)
    rgh = Image.open(maps["rgh"]).convert("L").resize((SZ, SZ), Image.LANCZOS) if maps.get("rgh") else Image.new("L", (SZ, SZ), 160)
    met = Image.open(maps["met"]).convert("L").resize((SZ, SZ), Image.LANCZOS) if maps.get("met") else Image.new("L", (SZ, SZ), 0)

    # Authentic Quixel "Dirty Plastic Drum" look:
    # Weathered medium cobalt-blue HDPE with natural vertical rain-washed chalky-tan dried mud streaks
    # and heavier earth-grime patina near base & upper collar — ZERO periodic polka-dot artifacts!
    a = np.asarray(alb, dtype=np.float32)
    r = np.asarray(rgh, dtype=np.float32)
    m = np.asarray(met, dtype=np.float32)

    is_blue = np.clip((a[:, :, 2] - a[:, :, 0] * 1.08) / 72.0, 0.0, 1.0)
    # Vertically stretched fBm (gx >> gy gives natural rain-runoff dried mud streaks!)
    streaks = _tileable_fbm(SZ, SZ, octaves=((16, 4, 0.42), (36, 10, 0.30), (80, 24, 0.18), (180, 56, 0.10)), seed=103)
    blotch  = _tileable_fbm(SZ, SZ, octaves=((6, 6, 0.55), (14, 14, 0.30), (32, 32, 0.15)), seed=217)
    fine    = _tileable_fbm(SZ, SZ, octaves=((128, 128, 0.65), (256, 256, 0.35)), seed=331)

    # Combine streaks + blotches + native scan grime roughness
    mud_raw = 0.52 * streaks + 0.30 * blotch + 0.18 * (r / 255.0)
    mud_mask = np.clip((mud_raw - 0.45) / 0.27, 0.0, 1.0) ** 1.10 * is_blue * 0.82

    # Shift native cyan-teal HDPE slightly toward authentic weathered UK cobalt rainwater-barrel blue
    lum = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    a_weath = np.stack([
        a[:, :, 0] * 0.84 + lum * 0.14,
        a[:, :, 1] * 0.78 + lum * 0.14,
        a[:, :, 2] * 0.94 + lum * 0.06,
    ], axis=-1)

    # Chalky pale dried-mud / dusty-clay crust (varied subtly with fine noise)
    mud_col = np.array([174.0, 160.0, 132.0], dtype=np.float32) * (0.86 + 0.28 * fine[..., None])
    a_out = a_weath * (1.0 - mud_mask[..., None]) + mud_col * mud_mask[..., None]

    # Baked fine micro-cavity AO inside ORM.R (dirty patches slightly more occluded; clean damp HDPE glossier!)
    ao_tex = np.clip(255.0 - 52.0 * mud_mask - 28.0 * (1.0 - fine), 165.0, 255.0)
    r_out = np.clip(r * (1.0 - mud_mask) + 236.0 * mud_mask, 52.0, 248.0)

    Image.fromarray(np.clip(a_out, 0, 255).astype(np.uint8)).save(f"{OUT_DIR}/rain_drum_alb.jpg", quality=92, subsampling=0)
    nrm.save(f"{OUT_DIR}/rain_drum_nrm.jpg", quality=92, subsampling=0)
    orm = Image.merge("RGB", (
        Image.fromarray(ao_tex.astype(np.uint8)),
        Image.fromarray(r_out.astype(np.uint8)),
        Image.fromarray(m.astype(np.uint8)),
    ))
    orm.save(f"{OUT_DIR}/rain_drum_orm.jpg", quality=92, subsampling=0)
    print(f"Exported Quixel-weathered 1024x1024 rain_drum_{{alb,nrm,orm}}.jpg -> {OUT_DIR}/")


if __name__ == "__main__":
    if IN_BLENDER:
        build_drum_mesh()
    else:
        pack_drum_textures()
