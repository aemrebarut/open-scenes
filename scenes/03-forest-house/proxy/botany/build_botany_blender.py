"""Photorealistic Northern Britain Botanical Community & Marso-PBR Environment Builder v2 (`build_botany_blender.py`).

Uses our delighted botanical herbarium specimen atlases + Marso Studio 6-pass PBR maps:
  - `sitka_bark_seamless` (tileable plated wet Sitka bark + lichen/moss + normal/roughness/displacement)
  - `scottish_floor_seamless` (tileable conifer needle litter, damp peat, moss + anti-tiling macro blend)
  - `lady_fern_frond_specimen` (premultiplied alpha + Marso normal/roughness + curved V-folded 3D frond ribbons!)
  - `sitka_twig_specimen` (premultiplied alpha + Marso normal/roughness + arched 3D Sitka needle sprays!)
  - `wet_stone_masonry`, `wet_slate_roof`, `mossy_corrugated_tin`, `weathered_shed_timber` (from locked plate v5.2)
  - Valley CC0 `bent-1.glb` (Agrostis capillaris) ecologically placed along damp clearing margins.

Exports compact WebGPU Hero Botany Bundle (`bundle/botany_v2_mesh.bin`, `bundle/botany_meta.json`,
`bundle/botany_fern_rgba.png`, `bundle/botany_fern_nrm.png`, `bundle/botany_sitka_rgba.png`, `bundle/botany_sitka_nrm.png`)
with per-vertex UV, normal, branch_id, arc_t, archetype_id, and material_id ready for 60 Hz WebGPU + NVIDIA Warp modal sway!
"""
import json, math, struct
from pathlib import Path
import numpy as np
import bpy, bmesh
from mathutils import Matrix, Quaternion, Vector


def load_marso_pbr(name: str, mat_dir: Path, uv_scale=(1.0, 1.0, 1.0), coat_weight=0.30, coat_rough=0.14, rough_mul=1.0, bump_str=0.35, val_mul=0.86, use_uv=False):
    m = bpy.data.materials.new(f"Marso_{name}")
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = uv_scale
    nt.links.new(tc.outputs["UV" if use_uv else "Object"], mp.inputs["Vector"])

    def add_tex(fname, non_color=False):
        p = mat_dir / fname
        if not p.exists():
            return None
        t = nt.nodes.new("ShaderNodeTexImage")
        img = bpy.data.images.load(str(p), check_existing=True)
        if non_color:
            img.colorspace_settings.name = "Non-Color"
        t.image = img
        t.projection = "FLAT" if use_uv else "BOX"
        if not use_uv:
            t.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        return t

    t_alb = add_tex("albedo.png", non_color=False)
    if t_alb:
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Value"].default_value = val_mul
        nt.links.new(t_alb.outputs["Color"], hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = add_tex("roughness.png", non_color=True)
    if t_rgh:
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.use_clamp = True
        mul.inputs[1].default_value = rough_mul
        nt.links.new(t_rgh.outputs["Color"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], bsdf.inputs["Roughness"])

    t_met = add_tex("metallic.png", non_color=True)
    if t_met:
        nt.links.new(t_met.outputs["Color"], bsdf.inputs["Metallic"])

    t_nrm = add_tex("normal.png", non_color=True)
    t_dsp = add_tex("displacement.png", non_color=True)
    if t_nrm:
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.85
        nt.links.new(t_nrm.outputs["Color"], nmap.inputs["Color"])
        if t_dsp:
            bump = nt.nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = bump_str
            bump.inputs["Distance"].default_value = 0.025
            nt.links.new(t_dsp.outputs["Color"], bump.inputs["Height"])
            nt.links.new(nmap.outputs["Normal"], bump.inputs["Normal"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        else:
            nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
        bsdf.inputs["Coat IOR"].default_value = 1.333
    return m


def load_botanical_specimen_mat(name: str, mat_dir: Path, rgba_name: str, hue_shift=0.5, sat_mul=0.92, val_mul=0.68, coat=0.28, sss=0.35):
    """Build two-sided translucent wet botanical shader from chroma-extracted RGBA + Marso Normal/Roughness."""
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    # Mix Principled BSDF with Translucent BSDF for authentic two-sided thin-leaf backlighting!
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    mix_sh.inputs["Fac"].default_value = 0.24
    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix_sh.inputs[2])

    # Transparent alpha cutout controlled cleanly by specimen RGBA alpha
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix_a = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
    nt.links.new(mix_sh.outputs["Shader"], mix_a.inputs[2])
    nt.links.new(mix_a.outputs["Shader"], out.inputs["Surface"])

    t_rgba = nt.nodes.new("ShaderNodeTexImage")
    t_rgba.image = bpy.data.images.load(str(mat_dir / rgba_name), check_existing=True)
    nt.links.new(t_rgba.outputs["Alpha"], mix_a.inputs["Fac"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Hue"].default_value = hue_shift
    hsv.inputs["Saturation"].default_value = sat_mul
    hsv.inputs["Value"].default_value = val_mul
    nt.links.new(t_rgba.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(hsv.outputs["Color"], transl.inputs["Color"])

    p_rgh = mat_dir / "roughness.png"
    if p_rgh.exists():
        t_r = nt.nodes.new("ShaderNodeTexImage")
        img_r = bpy.data.images.load(str(p_rgh), check_existing=True)
        img_r.colorspace_settings.name = "Non-Color"
        t_r.image = img_r
        mul_r = nt.nodes.new("ShaderNodeMath")
        mul_r.operation = "MULTIPLY"
        mul_r.use_clamp = True
        mul_r.inputs[1].default_value = 0.72
        nt.links.new(t_r.outputs["Color"], mul_r.inputs[0])
        nt.links.new(mul_r.outputs["Value"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = 0.36

    p_nrm = mat_dir / "normal.png"
    if p_nrm.exists():
        t_n = nt.nodes.new("ShaderNodeTexImage")
        img_n = bpy.data.images.load(str(p_nrm), check_existing=True)
        img_n.colorspace_settings.name = "Non-Color"
        t_n.image = img_n
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.90
        nt.links.new(t_n.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
        nt.links.new(nmap.outputs["Normal"], transl.inputs["Normal"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Scale"].default_value = 0.006
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
        bsdf.inputs["Coat Roughness"].default_value = 0.14
        bsdf.inputs["Coat IOR"].default_value = 1.333
    return m


def main():
    sd = Path("scenes/03-forest-house")
    site_dir = sd / "proxy/site"
    bot_dir = sd / "proxy/botany"
    bot_dir.mkdir(parents=True, exist_ok=True)
    mat_v1 = sd / "assets/materials"
    mat_v2 = sd / "assets/materials_v2"

    spec = json.loads((site_dir / "site_spec.json").read_text())
    dem_d = np.load(site_dir / "site_dem_clean.npz")
    dem_z = dem_d["dem_z"]
    rut_mask = dem_d["rut_mask"]
    X0, Y0 = [float(v) for v in dem_d["origin_xy"]]
    DX = DY = float(dem_d["cell_m"])
    NY, NX = dem_z.shape
    R_c2w = np.array(spec["camera"]["R_c2w"], np.float64)
    R_w2c = R_c2w.T

    def eval_dem(x, y):
        fx_ = np.clip((x - X0) / DX - 0.5, 0, NX - 1.001)
        fy_ = np.clip((y - Y0) / DY - 0.5, 0, NY - 1.001)
        x0_ = int(fx_); y0_ = int(fy_); tx = fx_ - x0_; ty = fy_ - y0_
        return float(
            dem_z[y0_, x0_] * (1 - tx) * (1 - ty)
            + dem_z[y0_, x0_ + 1] * tx * (1 - ty)
            + dem_z[y0_ + 1, x0_] * (1 - tx) * ty
            + dem_z[y0_ + 1, x0_ + 1] * tx * ty
        )

    def eval_slope(x, y):
        return math.hypot((eval_dem(x + 0.3, y) - eval_dem(x - 0.3, y)) / 0.6, (eval_dem(x, y + 0.3) - eval_dem(x, y - 0.3)) / 0.6)

    bpy.ops.wm.open_mainfile(filepath=str(site_dir / "site.blend"))
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.samples = 64
    scene.cycles.use_denoising = True
    scene.cycles.transparent_max_bounces = 24
    scene.render.resolution_x = 1376
    scene.render.resolution_y = 768
    scene.render.film_transparent = False

    for hide_name in ("Defender_110_RefBox", "Sitka_Sapling_Envelope"):
        o = bpy.data.objects.get(hide_name)
        if o:
            o.hide_render = True
            o.hide_viewport = True

    for c in spec["cylinders"]:
        if "sitka" in c["name"]:
            o = bpy.data.objects.get(c["name"])
            if o:
                o.scale.z = 1.65
                o.location.z += 0.325 * c["height_m"]

    # 1. Wire Seamless v2 + Architecture v1 Marso PBR materials!
    m_stone = load_marso_pbr("wet_stone_masonry", mat_v1 / "wet_stone_masonry", uv_scale=(0.35, 0.35, 0.35), coat_weight=0.28, rough_mul=0.88, bump_str=0.45)
    m_slate = load_marso_pbr("wet_slate_roof", mat_v1 / "wet_slate_roof", uv_scale=(0.45, 0.45, 0.45), coat_weight=0.55, coat_rough=0.10, rough_mul=0.72, bump_str=0.35)
    m_tin = load_marso_pbr("mossy_corrugated_tin", mat_v1 / "mossy_corrugated_tin", uv_scale=(0.40, 0.40, 0.40), coat_weight=0.45, coat_rough=0.14, rough_mul=0.78, bump_str=0.42)
    m_wood = load_marso_pbr("weathered_shed_timber", mat_v1 / "weathered_shed_timber", uv_scale=(0.55, 0.55, 0.55), coat_weight=0.22, rough_mul=0.92, bump_str=0.32)
    # Seamless tileable Sitka spruce bark & Scottish needle-litter woodland floor (ZERO seams or mist edges!)
    m_bark = load_marso_pbr("sitka_bark_seamless", mat_v2 / "sitka_bark_seamless", uv_scale=(1.4, 1.4, 0.65), coat_weight=0.20, rough_mul=0.92, bump_str=0.55, val_mul=0.62)
    m_floor = load_marso_pbr("scottish_floor_seamless", mat_v2 / "scottish_floor_seamless", uv_scale=(0.52, 0.52, 0.52), coat_weight=0.08, rough_mul=1.02, bump_str=0.45, val_mul=0.72)

    # Photorealistic botanical specimen shaders (Lady Fern green, Autumn Bracken russet, Sitka Spruce damp dark pine green!)
    m_fern = load_botanical_specimen_mat("LadyFern_Specimen", mat_v2 / "lady_fern_frond_specimen", "lady_fern_frond_specimen_rgba.png", hue_shift=0.50, sat_mul=0.90, val_mul=0.68, coat=0.32, sss=0.36)
    m_bracken = load_botanical_specimen_mat("Bracken_Specimen", mat_v2 / "lady_fern_frond_specimen", "lady_fern_frond_specimen_rgba.png", hue_shift=0.37, sat_mul=1.08, val_mul=0.48, coat=0.14, sss=0.20)
    m_sitka_twig = load_botanical_specimen_mat("SitkaTwig_Specimen", mat_v2 / "sitka_twig_specimen", "sitka_twig_specimen_rgba.png", hue_shift=0.44, sat_mul=0.68, val_mul=0.36, coat=0.28, sss=0.22)

    m_grass = bpy.data.materials.new("Molinia_Grass")
    bs_g = m_grass.node_tree.nodes.get("Principled BSDF")
    bs_g.inputs["Base Color"].default_value = (0.068, 0.092, 0.036, 1.0)
    bs_g.inputs["Roughness"].default_value = 0.45
    if "Coat Weight" in bs_g.inputs:
        bs_g.inputs["Coat Weight"].default_value = 0.22

    def assign_mat(obj_name, mat, slot=0):
        o = bpy.data.objects.get(obj_name)
        if o and o.type == "MESH":
            if len(o.data.materials) <= slot:
                o.data.materials.append(mat)
            else:
                o.data.materials[slot] = mat

    assign_mat("Stone_Cottage", m_stone)
    assign_mat("Stone_Chimney", m_stone)
    assign_mat("Roof_Slate", m_slate)
    assign_mat("Roof_Tin_Splice", m_tin)
    assign_mat("Workshop_Annex", m_wood)
    assign_mat("Terrain_Hillside", m_floor, slot=0)
    for c in spec["cylinders"]:
        if "sitka" in c["name"]:
            assign_mat(c["name"], m_bark)

    # ------------------------------------------------------------------
    # Live WebGPU Textured Hero Botany Collector (Camera Space!)
    #   Vertex layout (12 floats = 48 B):
    #     pos(3f), normal(3f), uv(2f), branch_id(1f), arc_t(1f), archetype_id(1f), mat_id(1f)
    #     mat_id: 0 = lady_fern_rgba, 1 = bracken (russet-tinted fern), 2 = sitka_twig_rgba, 3 = woody_bark
    # ------------------------------------------------------------------
    rng = np.random.default_rng(309)
    branches = []
    web_verts = []
    web_tris = []

    def w2c_pt(v: Vector) -> np.ndarray:
        return R_w2c @ np.array([v.x, v.y, v.z], np.float64)

    def w2c_dir(v: Vector) -> np.ndarray:
        d = R_w2c @ np.array([v.x, v.y, v.z], np.float64)
        return d / max(float(np.linalg.norm(d)), 1e-6)

    def register_branch(arch: int, anchor_w: Vector, dir_w: Vector, length_m: float, phase: float) -> int:
        bid = len(branches)
        branches.append({
            "id": bid,
            "archetype": arch,
            "anchor_cam": [round(float(x), 4) for x in w2c_pt(anchor_w)],
            "dir_cam": [round(float(x), 4) for x in w2c_dir(dir_w)],
            "length_m": round(float(length_m), 4),
            "phase": round(float(phase), 4),
        })
        return bid

    def add_curved_card_grid(bm, uv_layer, pts_grid, uvs_grid, bid, arch, mat_id, s_vals):
        """Add an (M x N) smoothly curved 3D mesh grid to both Blender bmesh (with UVs) and WebGPU binary buffer!"""
        M, N = len(pts_grid), len(pts_grid[0])
        bm_v = [[bm.verts.new(pts_grid[i][j]) for j in range(N)] for i in range(M)]
        # Compute smooth vertex normals in camera space
        c_pts = [[w2c_pt(pts_grid[i][j]) for j in range(N)] for i in range(M)]
        c_nrm = [[np.zeros(3, np.float64) for _ in range(N)] for _ in range(M)]
        for i in range(M - 1):
            for j in range(N - 1):
                p00, p10, p11, p01 = c_pts[i][j], c_pts[i + 1][j], c_pts[i + 1][j + 1], c_pts[i][j + 1]
                n1 = np.cross(p10 - p00, p11 - p00)
                n2 = np.cross(p11 - p00, p01 - p00)
                c_nrm[i][j] += n1 + n2
                c_nrm[i + 1][j] += n1
                c_nrm[i + 1][j + 1] += n1 + n2
                c_nrm[i][j + 1] += n2
        v_idx = [[0] * N for _ in range(M)]
        for i in range(M):
            for j in range(N):
                n = c_nrm[i][j]
                nl = float(np.linalg.norm(n))
                n = n / nl if nl > 1e-8 else np.array([0.0, 1.0, 0.0])
                v_idx[i][j] = len(web_verts)
                u, v = uvs_grid[i][j]
                web_verts.append((
                    float(c_pts[i][j][0]), float(c_pts[i][j][1]), float(c_pts[i][j][2]),
                    float(n[0]), float(n[1]), float(n[2]),
                    float(u), float(1.0 - v),  # WebGPU V=0 top!
                    float(bid), float(s_vals[i]), float(arch), float(mat_id),
                ))
        for i in range(M - 1):
            for j in range(N - 1):
                f = bm.faces.new((bm_v[i][j], bm_v[i][j + 1], bm_v[i + 1][j + 1], bm_v[i + 1][j]))
                f.smooth = True
                f.loops[0][uv_layer].uv = uvs_grid[i][j]
                f.loops[1][uv_layer].uv = uvs_grid[i][j + 1]
                f.loops[2][uv_layer].uv = uvs_grid[i + 1][j + 1]
                f.loops[3][uv_layer].uv = uvs_grid[i + 1][j]
                web_tris.append((v_idx[i][j], v_idx[i][j + 1], v_idx[i + 1][j + 1]))
                web_tris.append((v_idx[i][j], v_idx[i + 1][j + 1], v_idx[i + 1][j]))

    # ------------------------------------------------------------------
    # 2A. HERO CURVED V-FOLDED BROAD BUCKLER / LADY FERN CROWNS (Specimen Atlas!)
    # ------------------------------------------------------------------
    bm_ferns = bmesh.new(); uv_f = bm_ferns.loops.layers.uv.new("UVMap")
    bm_bracken = bmesh.new(); uv_b = bm_bracken.loops.layers.uv.new("UVMap")

    def build_fern_crown(cx, cy, n_fronds=12, scale=1.0, is_bracken=False):
        cz = eval_dem(cx, cy) - 0.03
        base_w = Vector((cx, cy, cz))
        bm_t = bm_bracken if is_bracken else bm_ferns
        uv_t = uv_b if is_bracken else uv_f
        mat_id = 1 if is_bracken else 0
        for fi in range(n_fronds):
            az = (fi / n_fronds) * 2.0 * math.pi + float(rng.uniform(-0.22, 0.22))
            flen = float(rng.uniform(0.62, 0.92)) * scale
            fwidth = flen * float(rng.uniform(0.66, 0.78))
            elev0 = float(rng.uniform(0.62, 1.05))
            arch = float(rng.uniform(1.05, 1.48))
            twist = float(rng.uniform(-0.24, 0.24))
            rad = Vector((math.cos(az), math.sin(az), 0.0))
            side0 = Vector((-math.sin(az), math.cos(az), 0.0))
            bid = register_branch(0, base_w, (rad * math.cos(elev0) + Vector((0, 0, math.sin(elev0)))), flen, float(rng.uniform(0, 6.283)))

            # Build 10 (length) x 5 (width) smoothly arched, V-folded, gently twisted 3D frond mesh!
            M, N = 10, 5
            pts_grid, uvs_grid, s_vals = [], [], []
            cur = base_w.copy()
            for i in range(M):
                s = i / (M - 1)
                s_vals.append(s)
                ang = elev0 - arch * (s ** 1.32)
                fwd = (rad * math.cos(ang) + Vector((0, 0, math.sin(ang)))).normalized()
                if i > 0:
                    cur = cur + fwd * (flen / (M - 1))
                # Gentle natural roll/twist along the frond
                ct, st = math.cos(twist * s), math.sin(twist * s)
                up0 = side0.cross(fwd).normalized()
                side = (side0 * ct + up0 * st).normalized()
                up = side.cross(fwd).normalized()
                row_p, row_u = [], []
                for j in range(N):
                    w_frac = (j / (N - 1)) * 2.0 - 1.0  # -1..+1 across frond
                    # Natural V-dihedral cup + slight outer pinna droop!
                    cup_z = 0.045 * flen * abs(w_frac) - 0.032 * flen * (w_frac * w_frac)
                    # Slight natural wave along the frond margin
                    ripple = 0.015 * flen * math.sin(s * 9.0 + fi) * abs(w_frac)
                    p = cur + side * (w_frac * 0.5 * fwidth) + up * (cup_z + ripple)
                    row_p.append(p)
                    row_u.append((0.5 + 0.49 * w_frac, s))
                pts_grid.append(row_p)
                uvs_grid.append(row_u)
            add_curved_card_grid(bm_t, uv_t, pts_grid, uvs_grid, bid, 0, mat_id, s_vals)

    fern_sites = [
        # Hero foreground bottom-left & bottom-center Lady Ferns (locked to v5.2 positions!)
        (-3.2, 4.7, 11, 1.05, False),
        (-2.2, 4.2, 10, 0.96, False),
        (-1.1, 4.1, 13, 1.18, False),
        ( 1.2, 4.0, 14, 1.24, False),
        ( 2.1, 4.4, 10, 0.96, False),
        # Mid-left green fern bank between Sitka trunks & pole
        (-4.3, 8.8, 10, 1.10, False),
        (-2.0, 9.2, 10, 1.05, False),
        # Cottage-margin ferns
        ( 0.4, 10.6, 11, 1.08, False),
        ( 1.8, 11.4, 10, 1.05, False),
        ( 0.8, 14.5, 10, 0.98, False),
        # Damp autumn russet bracken flanking the clearing
        (-0.2, 4.6, 9, 1.00, True),
        (-4.8, 7.2, 9, 1.12, True),
        (-2.6, 11.8, 9, 1.10, True),
        ( 3.2, 6.8, 8, 0.98, True),
    ]
    for fx_, fy_, nf, sc, is_br in fern_sites:
        build_fern_crown(fx_, fy_, n_fronds=nf, scale=sc, is_bracken=is_br)

    me_ferns = bpy.data.meshes.new("Hero_LadyFerns_v2")
    bm_ferns.to_mesh(me_ferns); bm_ferns.free()
    o_ferns = bpy.data.objects.new("Hero_LadyFerns_v2", me_ferns)
    o_ferns.data.materials.append(m_fern)
    scene.collection.objects.link(o_ferns)

    me_br = bpy.data.meshes.new("Hero_Bracken_v2")
    bm_bracken.to_mesh(me_br); bm_bracken.free()
    o_br = bpy.data.objects.new("Hero_Bracken_v2", me_br)
    o_br.data.materials.append(m_bracken)
    scene.collection.objects.link(o_br)

    # ------------------------------------------------------------------
    # 2B. HERO RIGHT SITKA SPRUCE SAPLING + OVERHANGING UPPER-LEFT SITKA BOUGHS
    #     Tapered woody skeletons + Dense 3D Curved Sitka Twig Sprays (Specimen Atlas!)
    # ------------------------------------------------------------------
    bm_wood = bmesh.new(); uv_w = bm_wood.loops.layers.uv.new("UVMap")
    bm_twigs = bmesh.new(); uv_tw = bm_twigs.loops.layers.uv.new("UVMap")

    def add_wood_tube(pts, r0, r1, sides, bid, arch):
        rings = []
        n = len(pts)
        for i, p in enumerate(pts):
            t = i / max(1, n - 1)
            r = r0 * (1 - t) + r1 * t
            tan = (pts[min(n - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
            ref = Vector((0, 0, 1)) if abs(tan.z) < 0.9 else Vector((1, 0, 0))
            u = tan.cross(ref).normalized()
            v = tan.cross(u).normalized()
            ring = []
            for k in range(sides):
                ang = k * 2.0 * math.pi / sides
                q = p + (u * math.cos(ang) + v * math.sin(ang)) * r
                ring.append((q, bm_wood.verts.new(q)))
            rings.append((t, ring))
        for i in range(n - 1):
            t0, rA = rings[i]; t1, rB = rings[i + 1]
            for k in range(sides):
                kn = (k + 1) % sides
                f = bm_wood.faces.new((rA[k][1], rA[kn][1], rB[kn][1], rB[k][1]))
                f.smooth = True

    def add_sitka_spray(origin: Vector, fwd_dir: Vector, up_hint: Vector, length: float, width: float, bid: int, arch: int, s_parent: float, droop=0.14):
        """Add a gently arched, cupped 4x3 3D Sitka spruce forked twig spray UV-mapped to sitka_twig_specimen!"""
        fwd = fwd_dir.normalized()
        side = fwd.cross(up_hint)
        if side.length < 1e-3:
            side = fwd.cross(Vector((1, 0, 0)))
        side.normalize()
        up = side.cross(fwd).normalized()
        M, N = 4, 3
        pts_grid, uvs_grid, s_vals = [], [], []
        for i in range(M):
            s = i / (M - 1)
            s_vals.append(min(1.0, s_parent + s * 0.25))
            c = origin + fwd * (length * s) - Vector((0, 0, droop * length * (s * s)))
            row_p, row_u = [], []
            for j in range(N):
                wf = (j / (N - 1)) * 2.0 - 1.0
                # Slight natural V-cup along needle fan
                cz = 0.07 * width * abs(wf)
                row_p.append(c + side * (wf * 0.5 * width) + up * cz)
                row_u.append((0.5 + 0.49 * wf, s))
            pts_grid.append(row_p)
            uvs_grid.append(row_u)
        add_curved_card_grid(bm_twigs, uv_tw, pts_grid, uvs_grid, bid, arch, 2, s_vals)

    # Hero Right Sitka Spruce Sapling (dense 10-whorl lush conifer silhouette!)
    sap_b = Vector(spec["sapling"]["base_w"])
    sap_b.z = eval_dem(sap_b.x, sap_b.y) - 0.05
    sap_h = 2.15
    sap_top = sap_b + Vector((0.02, -0.02, sap_h))
    sap_t_bid = register_branch(1, sap_b, Vector((0, 0, 1)), sap_h, 0.4)
    add_wood_tube([sap_b.lerp(sap_top, t) for t in np.linspace(0, 1, 8)], 0.042, 0.008, 7, sap_t_bid, 1)

    for wi in range(10):
        hf = 0.10 + 0.84 * (wi / 9.0)
        z_w = sap_b.z + hf * sap_h
        n_b = 7 if wi < 5 else (6 if wi < 8 else 5)
        b_len = 0.98 * (1.0 - 0.85 * (hf ** 1.06))
        for bi in range(n_b):
            az = (bi / n_b) * 2.0 * math.pi + wi * 0.82 + float(rng.uniform(-0.20, 0.20))
            anchor = Vector((sap_b.x, sap_b.y, z_w))
            rdir = Vector((math.cos(az), math.sin(az), 0.0))
            sdir = Vector((-math.sin(az), math.cos(az), 0.0))
            pts = [anchor + rdir * (b_len * s) + Vector((0, 0, -0.14 * b_len * math.sin(s * math.pi) + 0.10 * b_len * (s ** 1.4))) for s in np.linspace(0, 1, 5)]
            bid = register_branch(1, anchor, (pts[-1] - anchor).normalized(), b_len, float(rng.uniform(0, 6.283)))
            add_wood_tube(pts, 0.015 * (1 - 0.5 * hf), 0.003, 5, bid, 1)
            # Layered dense Sitka twig sprays along primary bough + angled lateral fans (crossed planes for full 3D volume!)
            for k in range(1, 5):
                sp = k / 4.0
                slen = max(0.18, b_len * (0.48 - 0.05 * k))
                # Main outward spray + rolled cross spray for 3D fullness from every angle
                for roll_deg in (-22, 24):
                    rr = math.radians(roll_deg)
                    up_h = Vector((0, 0, math.cos(rr))) + sdir * math.sin(rr)
                    add_sitka_spray(pts[k - 1], (pts[k] - pts[k - 1]).normalized() + Vector((0, 0, 0.12)), up_h, slen, slen * 0.92, bid, 1, sp)
                for sgn in (-1.0, 1.0):
                    ldir = (rdir * 0.62 + sdir * sgn * 0.78 + Vector((0, 0, 0.08))).normalized()
                    add_sitka_spray(pts[k - 1].lerp(pts[k], 0.5), ldir, Vector((0, 0, 1)) + sdir * (0.25 * sgn), slen * 0.85, slen * 0.82, bid, 1, sp)
    # Lush leader spire sprays at the top!
    for k in range(6):
        az = k * math.pi / 3.0
        add_sitka_spray(sap_top - Vector((0, 0, 0.28)), Vector((0.35 * math.cos(az), 0.35 * math.sin(az), 0.94)), Vector((math.cos(az + 1.5), math.sin(az + 1.5), 0)), 0.36, 0.30, sap_t_bid, 1, 0.9)

    # Lush Overhanging Upper-Left Mature Sitka Spruce Boughs (grafted onto T1, T2, T3!)
    left_trunks = [c for c in spec["cylinders"] if c["name"] in ("sitka_trunk_1_far_left", "sitka_trunk_2_left", "sitka_trunk_3_hero_L")]
    for tc in left_trunks:
        pb = Vector((R_c2w @ np.array(tc["base_cam"])).tolist())
        pt = Vector((R_c2w @ np.array(tc["top_cam"])).tolist())
        for bi in range(7):
            hf = 0.52 + 0.52 * (bi / 6.0)
            anchor = pb.lerp(pt, hf)
            az = float(rng.uniform(-0.55, 0.55))
            b_len = float(rng.uniform(2.2, 3.4))
            rdir = Vector((math.cos(az), math.sin(az), 0.0))
            sdir = Vector((-math.sin(az), math.cos(az), 0.0))
            pts = [anchor + rdir * (b_len * s) + Vector((0, 0, -0.32 * b_len * (s ** 1.45))) for s in np.linspace(0, 1, 6)]
            bid = register_branch(2, anchor, (pts[-1] - anchor).normalized(), b_len, float(rng.uniform(0, 6.283)))
            add_wood_tube(pts, 0.042, 0.008, 5, bid, 2)
            # Dense weeping Sitka foliage sprays hanging along every bough!
            for k in range(1, 6):
                sp = k / 5.0
                for sgn in (-1.0, 1.0):
                    for sub in (0.25, 0.72):
                        orig = pts[k - 1].lerp(pts[k], sub)
                        ldir = (rdir * 0.52 + sdir * sgn * 0.78 + Vector((0, 0, -0.32))).normalized()
                        slen = float(rng.uniform(0.62, 0.95)) * (1.15 - 0.14 * k)
                        add_sitka_spray(orig, ldir, Vector((0, 0, 1)) + sdir * (0.3 * sgn), slen, slen * 0.88, bid, 2, sp, droop=0.22)
                        # Cross-plane vertical-ish weeping shoot for silhouette richness against misty sky
                        add_sitka_spray(orig, (ldir + Vector((0, 0, -0.38))).normalized(), rdir, slen * 0.82, slen * 0.78, bid, 2, sp, droop=0.28)

    me_w = bpy.data.meshes.new("Hero_Sitka_Wood_v2")
    bm_wood.to_mesh(me_w); bm_wood.free()
    o_w = bpy.data.objects.new("Hero_Sitka_Wood_v2", me_w)
    o_w.data.materials.append(m_bark)
    scene.collection.objects.link(o_w)

    me_tw = bpy.data.meshes.new("Hero_Sitka_Sprays_v2")
    bm_twigs.to_mesh(me_tw); bm_twigs.free()
    o_tw = bpy.data.objects.new("Hero_Sitka_Sprays_v2", me_tw)
    o_tw.data.materials.append(m_sitka_twig)
    scene.collection.objects.link(o_tw)

    # 2C. Import Valley CC0 `bent-1.glb` & Scatter along Damp Clearing Margins
    valley_glb = sd / "assets/valley/bent-1.glb"
    v_cnt = 0
    if valley_glb.exists():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(valley_glb))
        imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        if imported:
            proto = sorted(imported, key=lambda o: len(o.data.polygons))[0]
            for ex in imported:
                if ex != proto:
                    bpy.data.objects.remove(ex, do_unlink=True)
            proto.data.materials.clear()
            proto.data.materials.append(m_grass)
            proto.hide_render = True
            proto.hide_viewport = True
            for _ in range(180):
                gx = float(rng.uniform(-8.5, 5.5))
                gy = float(rng.uniform(4.2, 16.5))
                if 0.2 < gx < 9.5 and 13.0 < gy < 20.5:
                    continue
                ix_ = int(np.clip((gx - X0) / DX, 0, NX - 1))
                iy_ = int(np.clip((gy - Y0) / DY, 0, NY - 1))
                if rut_mask[iy_, ix_] > 0.45 or eval_slope(gx, gy) > 0.65:
                    continue
                inst = bpy.data.objects.new(f"ValleyBent_{v_cnt:03d}", proto.data)
                inst.location = (gx, gy, eval_dem(gx, gy) - 0.02)
                sc = float(rng.uniform(0.78, 1.45))
                inst.scale = (sc, sc, sc * float(rng.uniform(0.85, 1.25)))
                inst.rotation_euler = (0.0, 0.0, float(rng.uniform(0, 6.283)))
                scene.collection.objects.link(inst)
                v_cnt += 1

    # ------------------------------------------------------------------
    # 3. EXPORT TEXTURED HERO BOTANY BUNDLE FOR 60 Hz WEBGPU!
    # ------------------------------------------------------------------
    bun = sd / "bundle"
    mv_np = np.asarray(web_verts, dtype=np.float32)
    mt_np = np.asarray(web_tris, dtype=np.uint32)
    with open(bun / "botany_v2_mesh.bin", "wb") as f:
        f.write(struct.pack("<4sII", b"BOT2", len(mv_np), len(mt_np)))
        f.write(mv_np.tobytes())
        f.write(mt_np.tobytes())

    # Copy specimen RGBA & Marso Normal maps directly into bundle/ so WebGPU loads them directly!
    import shutil
    shutil.copy2(mat_v2 / "lady_fern_frond_specimen/lady_fern_frond_specimen_rgba.png", bun / "botany_fern_rgba.png")
    shutil.copy2(mat_v2 / "lady_fern_frond_specimen/normal.png", bun / "botany_fern_nrm.png")
    shutil.copy2(mat_v2 / "sitka_twig_specimen/sitka_twig_specimen_rgba.png", bun / "botany_sitka_rgba.png")
    shutil.copy2(mat_v2 / "sitka_twig_specimen/normal.png", bun / "botany_sitka_nrm.png")

    meta = {
        "version": 2,
        "mesh_file": "botany_v2_mesh.bin",
        "modes_file": "botany_modes.json",
        "textures": {
            "fern_rgba": "botany_fern_rgba.png",
            "fern_nrm": "botany_fern_nrm.png",
            "sitka_rgba": "botany_sitka_rgba.png",
            "sitka_nrm": "botany_sitka_nrm.png",
        },
        "n_verts": int(len(mv_np)),
        "n_tris": int(len(mt_np)),
        "n_branches": int(len(branches)),
        "valley_grass_instances": v_cnt,
        "branches": branches,
    }
    (bun / "botany_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"Botany v2 built: {len(branches)} branches, {len(mt_np)} curved specimen tris, {v_cnt} Valley CC0 grass instances")

    # 4. Save forest_scene_v2.blend & render 3 Cycles OptiX macro/camera verification shots!
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.58, 0.65, 0.72, 1.0)
    bg.inputs["Strength"].default_value = 1.15

    bpy.ops.wm.save_as_mainfile(filepath=str(bot_dir / "forest_scene_v2.blend"))

    main_cam = bpy.data.objects["MainCam"]
    scene.camera = main_cam
    scene.render.filepath = str(bot_dir / "verify_v2_cam.png")
    bpy.ops.render.render(write_still=True)

    cam_m_d = bpy.data.cameras.new("MacroFernCam"); cam_m_d.lens = 50.0
    cam_m = bpy.data.objects.new("MacroFernCam", cam_m_d); scene.collection.objects.link(cam_m)
    fern_t = Vector((1.2, 4.0, eval_dem(1.2, 4.0) + 0.25))
    cam_m.location = fern_t + Vector((-0.65, -1.55, 0.88))
    cam_m.rotation_euler = (fern_t - cam_m.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_m
    scene.render.filepath = str(bot_dir / "verify_v2_macro_fern.png")
    bpy.ops.render.render(write_still=True)

    cam_s_d = bpy.data.cameras.new("SaplingCam"); cam_s_d.lens = 45.0
    cam_s = bpy.data.objects.new("SaplingCam", cam_s_d); scene.collection.objects.link(cam_s)
    sap_t = sap_b + Vector((0, 0, 1.05))
    cam_s.location = sap_t + Vector((-1.4, -2.6, 0.55))
    cam_s.rotation_euler = (sap_t - cam_s.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_s
    scene.render.filepath = str(bot_dir / "verify_v2_sapling.png")
    bpy.ops.render.render(write_still=True)

    scene.camera = main_cam
    bpy.ops.wm.save_as_mainfile(filepath=str(bot_dir / "forest_scene_v2.blend"))
    print("DONE v2!")


if __name__ == "__main__":
    main()
