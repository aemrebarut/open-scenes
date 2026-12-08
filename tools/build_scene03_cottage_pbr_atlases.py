from pathlib import Path
#!/usr/bin/env python3
"""
Real Marso Studio Photogrammetry & Quixel Megascans PBR Atlas + Interior Props Compiler
for Scene 03 Highland Cottage (`tools/build_scene03_cottage_pbr_atlases.py`).

ZERO procedural/gimmicky placeholder props!
Outputs:
  1. Architectural Scanned PBR Atlas (2048x1024, 4x2 grid of 512x512 seamless tiles):
       scenes/03-forest-house/terrain/hero_assets/cottage_arch_alb.jpg
       scenes/03-forest-house/terrain/hero_assets/cottage_arch_nrm.jpg
       scenes/03-forest-house/terrain/hero_assets/cottage_arch_orm.jpg
     Built strictly from Marso Studio I2M plate-decomposed PBR packs (wet_stone_masonry,
     wet_slate_roof, mossy_corrugated_tin, weathered_shed_timber), Quixel Megascans 2K
     Wood_qklqdtp0_2K (wood_split_pbr), and Poly Haven rough_wood_polyhaven.
  2. Curated Marso Photogrammetry Scanned Interior Props (24 real SimReady USD scans,
     30 grounded storytelling instances across Room 1 & Room 2, 2048x2048 6x6 PBR Atlas):
       scenes/03-forest-house/terrain/hero_assets/scene03_cottage_props.hmesh
       scenes/03-forest-house/terrain/hero_assets/cottage_props_alb.jpg
       scenes/03-forest-house/terrain/hero_assets/cottage_props_nrm.jpg
       scenes/03-forest-house/terrain/hero_assets/cottage_props_orm.jpg

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_scene03_cottage_pbr_atlases.py
"""
import json, math, os, struct
import numpy as np
try:
    import bpy
    import bmesh
    from mathutils import Vector, Matrix
    IN_BLENDER = True
except ImportError:
    IN_BLENDER = False
    from PIL import Image

LIGHTS_PATH = "scenes/03-forest-house/terrain/hero_assets/cottage_lights.json"
ATLAS_SPEC  = "scenes/03-forest-house/terrain/hero_assets/cottage_props_atlas_spec.json"
MARSO_DIR   = "scenes/03-forest-house/assets/marso_props"
MAT_DIR     = "scenes/03-forest-house/assets/materials"
MAT2_DIR    = "scenes/03-forest-house/assets/materials_v2"
QUIXEL_WOOD = "scenes/03-forest-house/quixel_refs/wood_split_pbr"
OUT_DIR     = "scenes/03-forest-house/terrain/hero_assets"
STUDY_DIR   = str(Path(__file__).resolve().parents[1] / "scratch/cottage_study")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(STUDY_DIR, exist_ok=True)


def load_rgb_crop(path, size, fallback=(128, 128, 128), crop_frac=None):
    if path and os.path.exists(path):
        im = Image.open(path).convert("RGB")
        if crop_frac:
            w, h = im.size
            x0, y0, x1, y1 = crop_frac
            im = im.crop((int(w*x0), int(h*y0), int(w*x1), int(h*y1)))
        return im.resize((size, size), Image.LANCZOS)
    return Image.new("RGB", (size, size), fallback)


def load_gray_crop(path, size, fallback=180, crop_frac=None):
    if path and os.path.exists(path):
        im = Image.open(path).convert("L")
        if crop_frac:
            w, h = im.size
            x0, y0, x1, y1 = crop_frac
            im = im.crop((int(w*x0), int(h*y0), int(w*x1), int(h*y1)))
        return im.resize((size, size), Image.LANCZOS)
    return Image.new("L", (size, size), fallback)


def load_rgb(path, size, fallback=(128, 128, 128)):
    return load_rgb_crop(path, size, fallback, None)


def load_gray(path, size, fallback=180):
    return load_gray_crop(path, size, fallback, None)


def build_architectural_pbr_atlas():
    """Packs 8 clean seamless Marso I2M + Quixel 2K + Poly Haven PBR materials into a 2048x1024 (4x2) atlas."""
    TILE = 512
    alb_a = Image.new("RGB", (TILE * 4, TILE * 2), (128, 128, 128))
    nrm_a = Image.new("RGB", (TILE * 4, TILE * 2), (128, 128, 255))
    orm_a = Image.new("RGB", (TILE * 4, TILE * 2), (255, 190, 0))

    # Find rough_wood_polyhaven maps (100% seamless scanned rough weathered timber!)
    ph_dir = f"{MAT2_DIR}/rough_wood_polyhaven"
    ph_alb = ph_nrm = ph_rgh = None
    if os.path.isdir(ph_dir):
        for fn in os.listdir(ph_dir):
            fl = fn.lower()
            fp = os.path.join(ph_dir, fn)
            if "diff" in fl or "alb" in fl or "col" in fl: ph_alb = fp
            elif "nor" in fl: ph_nrm = fp
            elif "rough" in fl or "arm" in fl: ph_rgh = fp

    # 8 clean tiles: (col, row, alb, nrm, ao, rgh, met, crop_frac, post_mode)
    specs = [
        # Tile 0: Marso I2M Wet Scottish Granite Masonry (clean stone-only crop, ZERO ferns!)
        (0, 0, f"{MAT_DIR}/wet_stone_masonry/albedo.png", f"{MAT_DIR}/wet_stone_masonry/normal.png", None, f"{MAT_DIR}/wet_stone_masonry/roughness.png", f"{MAT_DIR}/wet_stone_masonry/metallic.png", (0.14, 0.08, 0.78, 0.56), "none"),
        # Tile 1: Marso I2M Wet Scottish Slate Roof (clean slate-only crop, ZERO flashing!)
        (1, 0, f"{MAT_DIR}/wet_slate_roof/albedo.png", f"{MAT_DIR}/wet_slate_roof/normal.png", None, f"{MAT_DIR}/wet_slate_roof/roughness.png", f"{MAT_DIR}/wet_slate_roof/metallic.png", (0.04, 0.04, 0.64, 0.58), "none"),
        # Tile 2: Marso I2M Mossy Corrugated Iron Roof (straightened upright ribs, ZERO sky/trees!)
        (2, 0, f"{MAT_DIR}/mossy_corrugated_tin/albedo.png", f"{MAT_DIR}/mossy_corrugated_tin/normal.png", None, f"{MAT_DIR}/mossy_corrugated_tin/roughness.png", f"{MAT_DIR}/mossy_corrugated_tin/metallic.png", (0.28, 0.16, 0.78, 0.78), "straight_tin"),
        # Tile 3: Dark Creosoted Shed Timber (seamless Poly Haven weathered timber darkened to authentic Scottish creosote!)
        (3, 0, ph_alb, ph_nrm, None, ph_rgh, None, None, "creosote_timber"),
        # Tile 4: Quixel Megascans 2K Weathered Split Wood (Wood_qklqdtp0_2K) — scarred workbench, table, beams!
        (0, 1, f"{QUIXEL_WOOD}/Wood_qklqdtp0_2K_BaseColor.jpg", f"{QUIXEL_WOOD}/Wood_qklqdtp0_2K_Normal.jpg", f"{QUIXEL_WOOD}/Wood_qklqdtp0_2K_AO.jpg", f"{QUIXEL_WOOD}/Wood_qklqdtp0_2K_Roughness.jpg", None, None, "warm_wood"),
        # Tile 5: Poly Haven Rough Aged Timber — peeling weathered putty window mullions, sashes, rafters!
        (1, 1, ph_alb, ph_nrm, None, ph_rgh, None, None, "aged_putty_wood"),
        # Tile 6: Interior Lime-Washed Rough Stone Croft Plaster (clean stone-only normal + warm aged plaster albedo!)
        (2, 1, f"{MAT_DIR}/wet_stone_masonry/albedo.png", f"{MAT_DIR}/wet_stone_masonry/normal.png", None, f"{MAT_DIR}/wet_stone_masonry/roughness.png", None, (0.14, 0.08, 0.78, 0.56), "limewash"),
        # Tile 7: Oxidized Cast-Iron / Dark Weathered Metal (seamless micro-pitted dark iron — stove, latches, lamp shades!)
        (3, 1, f"{MAT_DIR}/wet_stone_masonry/albedo.png", f"{MAT_DIR}/wet_stone_masonry/normal.png", None, f"{MAT_DIR}/wet_stone_masonry/roughness.png", None, (0.20, 0.14, 0.70, 0.52), "cast_iron"),
    ]

    for col, row, p_alb, p_nrm, p_ao, p_rgh, p_met, cfrac, mode in specs:
        a = load_rgb_crop(p_alb, TILE, (128,128,128), cfrac)
        n = load_rgb_crop(p_nrm, TILE, (128,128,255), cfrac)
        ao = load_gray_crop(p_ao, TILE, 255, cfrac)
        rg = load_gray_crop(p_rgh, TILE, 195, cfrac)
        mt = load_gray_crop(p_met, TILE, 0, cfrac)

        arr = np.asarray(a, dtype=np.float32)
        if mode == "straight_tin":
            # Straighten the ~26-degree perspective roof angle into clean upright corrugated iron ribs!
            a = a.rotate(-26, resample=Image.BICUBIC).crop((96, 96, TILE - 96, TILE - 96)).resize((TILE, TILE), Image.LANCZOS)
            n = n.rotate(-26, resample=Image.BICUBIC).crop((96, 96, TILE - 96, TILE - 96)).resize((TILE, TILE), Image.LANCZOS)
            rg = rg.rotate(-26, resample=Image.BICUBIC).crop((96, 96, TILE - 96, TILE - 96)).resize((TILE, TILE), Image.LANCZOS)
            arr = np.asarray(a, dtype=np.float32)
        elif mode == "creosote_timber":
            arr = np.clip(arr * np.array([0.42, 0.40, 0.38]), 0, 255)
        elif mode == "warm_wood":
            arr = np.clip(arr * np.array([0.74, 0.62, 0.48]), 0, 255)
        elif mode == "aged_putty_wood":
            arr = np.clip(arr * np.array([0.92, 0.90, 0.87]), 0, 255)
        elif mode == "limewash":
            lum = 0.299*arr[:,:,0] + 0.587*arr[:,:,1] + 0.114*arr[:,:,2]
            lum_n = np.clip((lum - 35.0) / 140.0, 0.0, 1.0)
            arr = np.stack([
                122.0 + 70.0 * lum_n,
                114.0 + 64.0 * lum_n,
                98.0  + 54.0 * lum_n,
            ], axis=-1)
            rg = Image.fromarray(np.full((TILE, TILE), 225, dtype=np.uint8))
        elif mode == "cast_iron":
            lum = 0.299*arr[:,:,0] + 0.587*arr[:,:,1] + 0.114*arr[:,:,2]
            arr = np.stack([26.0 + 0.18*lum, 28.0 + 0.18*lum, 30.0 + 0.18*lum], axis=-1)
            rg = Image.fromarray(np.full((TILE, TILE), 118, dtype=np.uint8))
            mt = Image.fromarray(np.full((TILE, TILE), 190, dtype=np.uint8))

        a_out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        orm = Image.merge("RGB", (ao, rg, mt))
        alb_a.paste(a_out, (col * TILE, row * TILE))
        nrm_a.paste(n, (col * TILE, row * TILE))
        orm_a.paste(orm, (col * TILE, row * TILE))

    alb_a.save(f"{OUT_DIR}/cottage_arch_alb.jpg", quality=92, subsampling=0)
    nrm_a.save(f"{OUT_DIR}/cottage_arch_nrm.jpg", quality=92, subsampling=0)
    orm_a.save(f"{OUT_DIR}/cottage_arch_orm.jpg", quality=92, subsampling=0)
    print(f"Exported Architectural PBR Atlas (2048x1024, 8 real Marso/Quixel tiles) -> {OUT_DIR}/cottage_arch_*.jpg")
    return alb_a


def trace_tex_image(sock, depth=0):
    """Recursively traces a Principled BSDF input socket back to its source TEX_IMAGE filepath."""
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


def extract_material_maps(mat):
    """Returns dict {alb, nrm, rgh, met, base_col, rough_val, met_val} from a Blender USD Principled BSDF."""
    out = {"alb": None, "nrm": None, "rgh": None, "met": None, "base_col": (0.5, 0.5, 0.5), "rough_val": 0.65, "met_val": 0.0}
    if not mat or not mat.node_tree:
        return out
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return out
    out["alb"] = trace_tex_image(bsdf.inputs.get("Base Color"))
    out["nrm"] = trace_tex_image(bsdf.inputs.get("Normal"))
    out["rgh"] = trace_tex_image(bsdf.inputs.get("Roughness"))
    out["met"] = trace_tex_image(bsdf.inputs.get("Metallic"))
    if bsdf.inputs.get("Base Color") and not out["alb"]:
        c = bsdf.inputs["Base Color"].default_value
        out["base_col"] = (float(c[0]), float(c[1]), float(c[2]))
    if bsdf.inputs.get("Roughness") and not out["rgh"]:
        out["rough_val"] = float(bsdf.inputs["Roughness"].default_value)
    if bsdf.inputs.get("Metallic") and not out["met"]:
        out["met_val"] = float(bsdf.inputs["Metallic"].default_value)
    return out


def pad_cell(img, inner_size, pad):
    """Resizes image to inner_size and extends edge pixels outward by `pad` px to eliminate mipmap seam bleed."""
    im = img.resize((inner_size, inner_size), Image.LANCZOS)
    arr = np.asarray(im)
    if arr.ndim == 3:
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    else:
        padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="edge")
    return Image.fromarray(padded)


def build_marso_props_hmesh_and_atlas():
    with open(LIGHTS_PATH) as f:
        meta = json.load(f)

    M_r1 = Matrix(meta["room1"]["M"])
    M_r2 = Matrix(meta["room2"]["M"])
    r1 = meta["room1"]
    r2 = meta["room2"]
    wb_z = r2["wb_z"]
    R1_D = r1["D"]
    R2_D = r2["D"]
    w1_x = r1["w1_x"]
    w1_sz = r1["w1_sill_z"]
    tx, ty, tz = r1["table_x"], r1["table_y"], r1["table_z"]
    dx0, dx1 = r1["dresser_x0"], r1["dresser_x1"]
    py_scr = r2["py_scr"]

    # Carefully art-directed placement of 30 grounded instances across ALL 24 curated worn Marso scans!
    # Tuple: (slug, room_key, room_id_tag, (x, y, z), yaw_deg, scale, tilt_x_deg, tilt_y_deg, target_tris, ao_base)
    PLACEMENTS = [
        # === WORKSHOP W3R WINDOWSILL & WORKBENCH (primary visual focus right behind glass!) ===
        ("vintage_enamel_mug",     "r2", 0.80, (0.48, 0.14, wb_z),      35.0, 1.05,  0.0, 0.0,  700, 0.90),
        ("messy_paint_can",        "r2", 0.80, (0.74, 0.16, wb_z),     -22.0, 1.02,  0.0, 0.0,  950, 0.90),
        ("old_paint_can",          "r2", 0.80, (0.94, 0.22, wb_z),      48.0, 1.00,  0.0, 0.0,  850, 0.88),
        ("g_clamp",                "r2", 0.80, (1.14, 0.14, wb_z),      28.0, 1.05, 90.0, 0.0,  750, 0.86),
        ("vintage_oil_can",        "r2", 0.80, (1.30, 0.17, wb_z),     -32.0, 1.10,  0.0, 0.0,  950, 0.92),
        ("pewter_mug",             "r2", 0.80, (1.50, 0.14, wb_z),     115.0, 1.08,  0.0, 0.0,  700, 0.88),
        ("spring_clamp",           "r2", 0.80, (1.65, 0.19, wb_z),     -40.0, 1.05, 90.0, 0.0,  650, 0.86),
        ("puukko_knife",           "r2", 0.80, (1.16, 0.36, wb_z),      62.0, 1.15,  0.0, 0.0,  650, 0.88),
        ("metal_toolbox",          "r2", 0.80, (1.88, 0.34, wb_z),     -14.0, 0.96,  0.0, 0.0, 1800, 0.88),
        ("painted_terracotta_pot", "r2", 0.80, (2.22, 0.15, wb_z),      18.0, 1.06,  0.0, 0.0,  750, 0.90),

        # === WORKSHOP W3Lb & W3La RETURN BENCH & PORCH FLOOR (visible through porch-left windows!) ===
        ("coiled_rope",            "r2", 0.80, (0.34, 0.56, wb_z),      24.0, 1.05,  0.0, 0.0,  850, 0.88),
        ("military_canteen",       "r2", 0.80, (0.28, 0.86, wb_z),     -55.0, 1.05,  0.0, 0.0,  800, 0.88),
        ("carved_wooden_chest",    "r2", 0.80, (0.36, 1.16, wb_z),      78.0, 1.15,  0.0, 0.0,  950, 0.86),
        ("antique_bar_stool",      "r2", 0.80, (1.02, 0.95, 0.0),       15.0, 0.95,  0.0, 0.0, 1000, 0.78),
        # Muddy boots tucked realistically on the porch plank floor near entryway & under return bench!
        ("muddy_work_boot",        "r2", 0.35, (0.42, 1.24, 0.0),       42.0, 1.05,  0.0, 0.0,  900, 0.72),
        ("muddy_wellington_boot",  "r2", 0.35, (0.64, 1.18, 0.0),       18.0, 1.05,  0.0, 0.0,  850, 0.72),

        # === WORKSHOP W4 FAR-RIGHT BAY (potting & utility end behind corrugated steel wall!) ===
        ("galvanized_bucket",      "r2", 0.80, (3.12, 0.30, wb_z),     -28.0, 0.96,  0.0, 0.0, 1100, 0.90),
        ("glazed_ceramic_planter", "r2", 0.80, (3.54, 0.16, wb_z),      40.0, 1.12,  0.0, 0.0,  750, 0.90),
        ("painted_terracotta_pot", "r2", 0.80, (3.76, 0.22, wb_z),     142.0, 1.00,  0.0, 0.0,  750, 0.88),
        ("garden_trowel",          "r2", 0.80, (3.44, 0.38, wb_z),     -34.0, 1.10,  0.0, 0.0,  700, 0.88),
        ("old_paint_can",          "r2", 0.80, (2.82, 0.26, 0.26),      85.0, 1.05,  0.0, 0.0,  850, 0.68),
        ("galvanized_bucket",      "r2", 0.80, (3.48, 0.32, 0.26),      60.0, 1.02,  0.0, 0.0, 1100, 0.68),
        # Back workshop high wall shelf (depth layering visible in parallax!)
        ("messy_paint_can",        "r2", 0.80, (2.15, R2_D - 0.18, 1.67), 15.0, 1.05, 0.0, 0.0, 950, 0.82),
        ("vintage_oil_can",        "r2", 0.80, (2.72, R2_D - 0.18, 1.67), -20.0, 1.05, 0.0, 0.0, 950, 0.82),
        ("coiled_rope",            "r2", 0.80, (3.42, R2_D - 0.18, 1.67), 8.0,  1.00, 0.0, 0.0, 850, 0.82),

        # === BACK-WALL FLOOR PROPS (bucket, cans, wooden tool chest on crate, terracotta pots tucked along lower wall!) ===
        ("galvanized_bucket",      "r2", 0.80, (1.76, R2_D - 0.28, 0.00), -35.0, 1.02, 0.0, 0.0, 1100, 0.74),
        ("old_paint_can",          "r2", 0.80, (2.14, R2_D - 0.22, 0.00),  28.0, 1.06, 0.0, 0.0,  850, 0.72),
        ("messy_paint_can",        "r2", 0.80, (2.32, R2_D - 0.30, 0.00), -18.0, 1.04, 0.0, 0.0,  950, 0.74),
        ("carved_wooden_chest",    "r2", 0.80, (2.74, R2_D - 0.25, 0.34),  12.0, 1.18, 0.0, 0.0,  950, 0.78),
        ("painted_terracotta_pot", "r2", 0.80, (3.26, R2_D - 0.24, 0.00),  64.0, 1.12, 0.0, 0.0,  750, 0.74),
        ("glazed_ceramic_planter", "r2", 0.80, (3.54, R2_D - 0.26, 0.00), -42.0, 1.15, 0.0, 0.0,  750, 0.74),

        # === HUNG TOOLS & GEAR MOUNTED ON THE BACK WALL PEGS & PEGBOARD! ===
        ("copper_saucepan",        "r2", 0.80, (1.42, R2_D - 0.13, 1.24),  0.0, 0.96, 90.0, 0.0,  850, 0.82),
        ("coiled_rope",            "r2", 0.80, (1.78, R2_D - 0.14, 1.08),  0.0, 0.95, 90.0, 0.0,  850, 0.80),
        ("g_clamp",                "r2", 0.80, (2.36, R2_D - 0.13, 1.10),  0.0, 1.08, 90.0, 0.0,  750, 0.82),
        ("spring_clamp",           "r2", 0.80, (2.64, R2_D - 0.13, 1.16),  0.0, 1.08, 90.0, 0.0,  650, 0.82),
        ("garden_trowel",          "r2", 0.80, (3.52, R2_D - 0.13, 1.08),  0.0, 1.15, 90.0, 0.0,  700, 0.82),

        # === MAIN STONE CROFT ROOM 1 (visible through W1 1-over-1 sash window!) ===
        # Speckled glazed stoneware jug right on W1's deep inner stone sill!
        ("ceramic_jug_glazed",     "r1", 0.00, (w1_x + 0.09, 0.11, w1_sz), -35.0, 1.02, 0.0, 0.0, 850, 0.90),
        # Rustic stoneware pitcher, teapot, enamel mug & glazed ceramic plate on oak farmhouse table!
        ("ceramic_pitcher",        "r1", 0.00, (tx - 0.22, ty - 0.08, tz),  28.0, 1.08, 0.0, 0.0, 850, 0.90),
        ("ceramic_teapot",         "r1", 0.00, (tx + 0.12, ty + 0.04, tz), -42.0, 1.06, 0.0, 0.0, 900, 0.90),
        ("vintage_enamel_mug",     "r1", 0.00, (tx - 0.02, ty - 0.18, tz),  65.0, 1.05, 0.0, 0.0, 700, 0.88),
        ("glazed_ceramic_plate",   "r1", 0.00, (tx + 0.34, ty - 0.10, tz),  12.0, 1.05, 0.0, 0.0, 650, 0.88),
        # Antique wooden & green-leather bar stool beside farmhouse table
        ("antique_bar_stool",      "r1", 0.00, (tx - 0.72, ty + 0.05, 0.0), 25.0, 0.95, 0.0, 0.0, 1000, 0.76),
        # Tarnished copper saucepan sitting on top of the cast-iron hearth stove!
        ("copper_saucepan",        "r1", 0.00, (0.28, 1.74, 0.68),          40.0, 1.05, 0.0, 0.0, 850, 0.84),
        # Stocked Highland croft dresser back shelves (visible in deep parallax behind W1!)
        ("carved_wooden_chest",    "r1", 0.00, (dx0 + 0.35, R1_D - 0.22, 0.78), 6.0, 1.25, 0.0, 0.0, 950, 0.78),
        ("glazed_ceramic_plate",   "r1", 0.00, (dx0 + 0.85, R1_D - 0.14, 1.18), 0.0, 1.10, 78.0, 0.0, 650, 0.86),
        ("glazed_ceramic_plate",   "r1", 0.00, (dx0 + 1.15, R1_D - 0.14, 1.18), 0.0, 1.10, 78.0, 0.0, 650, 0.86),
        ("ceramic_jug_glazed",     "r1", 0.00, (dx0 + 0.55, R1_D - 0.18, 1.38), 22.0, 1.02, 0.0, 0.0, 850, 0.84),
    ]

    # Collect unique slugs used
    unique_slugs = sorted({p[0] for p in PLACEMENTS})
    print(f"\nCompiling {len(PLACEMENTS)} grounded instances from {len(unique_slugs)} unique Marso photogrammetry scans...")

    # Pass 1: Load each unique Marso USD once, decimate cleanly per mesh, record local geometry + material texture maps!
    prop_cache = {}   # slug -> list of {verts: [(x,y,z)], nrms: [...], uvs: [...], tris: [...], mat_key: str}
    mat_bank = {}     # mat_key -> {alb, nrm, rgh, met, base_col, rough_val, met_val}

    # Target tri budget per slug (max requested across placements)
    slug_tri_budget = {}
    for p in PLACEMENTS:
        slug_tri_budget[p[0]] = max(slug_tri_budget.get(p[0], 0), p[8])

    for slug in unique_slugs:
        usda = os.path.join(MARSO_DIR, slug, "asset.usda")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.usd_import(filepath=usda)
        meshes = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.polygons) > 0]
        if not meshes:
            print(f"  WARN: no meshes in {slug}")
            continue

        # Compute full asset world bbox so we center X/Y and ground Z_min = 0.0!
        mn = Vector((1e9, 1e9, 1e9))
        mx = Vector((-1e9, -1e9, -1e9))
        tot_polys = sum(len(o.data.polygons) for o in meshes)
        for o in meshes:
            mw = o.matrix_world
            for c in o.bound_box:
                w = mw @ Vector(c)
                mn.x = min(mn.x, w.x); mn.y = min(mn.y, w.y); mn.z = min(mn.z, w.z)
                mx.x = max(mx.x, w.x); mx.y = max(mx.y, w.y); mx.z = max(mx.z, w.z)
        center_off = Vector((0.5 * (mn.x + mx.x), 0.5 * (mn.y + mx.y), mn.z))

        budget = slug_tri_budget[slug]
        ratio = min(1.0, max(0.002, budget / max(float(tot_polys), 1.0)))

        parts = []
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for o in meshes:
            # CRITICAL: Quixel/Marso USD meshes often import with unwelded per-face-corner vertices!
            # Weld duplicate vertices FIRST before Collapse Decimate so decimation NEVER shreds meshes into torn triangles!
            wmod = o.modifiers.new("Weld", "WELD")
            wmod.merge_threshold = 0.0005
            if ratio < 0.98 and len(o.data.polygons) > 80:
                mod = o.modifiers.new("Dec", "DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = max(ratio, 0.06, 96.0 / max(len(o.data.polygons), 1))
                mod.delimit = {'UV'}
                mod.use_collapse_triangulate = True
            depsgraph.update()
            eo = o.evaluated_get(depsgraph)
            me = eo.to_mesh()
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            bm.transform(o.matrix_world)
            for v in bm.verts:
                v.co -= center_off
            bm.normal_update()

            uv_lay = bm.loops.layers.uv.active
            # Group triangles by material_index so every sub-material gets its EXACT scanned PBR texture!
            by_mi = {}
            for f in bm.faces:
                if len(f.verts) != 3:
                    continue
                mi = f.material_index
                mat = o.data.materials[mi] if (mi < len(o.data.materials) and o.data.materials[mi]) else None
                mname = mat.name if mat else "default"
                mat_key = f"{slug}::{mname}"
                if mat_key not in mat_bank:
                    mat_bank[mat_key] = extract_material_maps(mat)
                lst = by_mi.setdefault(mat_key, [])
                tri_v = []
                for l in f.loops:
                    co = l.vert.co
                    n = l.vert.normal
                    if n.length < 1e-5:
                        n = f.normal
                    if uv_lay:
                        u, v = l[uv_lay].uv
                        # Flip V for WebGPU top-left image origin, wrap cleanly into [0,1]
                        uv = (float(u % 1.0), float((1.0 - (v % 1.0)) % 1.0))
                    else:
                        uv = (0.5, 0.5)
                    tri_v.append(((co.x, co.y, co.z), (n.x, n.y, n.z), uv))
                lst.append(tri_v)
            for mk, tlist in by_mi.items():
                parts.append((mk, tlist))
            bm.free()
            eo.to_mesh_clear()

        nt = sum(len(tl) for _, tl in parts)
        prop_cache[slug] = parts
        print(f"  Cached {slug:24s}: {tot_polys:7d} -> {nt:4d} tris ({len(parts)} mat parts)")

    # Pass 2: Compute exact 6x6 2048x2048 atlas UV boxes and save ATLAS_SPEC for system python3 PIL packer!
    mat_keys = sorted(mat_bank.keys())
    n_mats = len(mat_keys)
    GRID = math.ceil(math.sqrt(n_mats))
    ATLAS = 2048
    CELL = ATLAS // GRID
    PAD = 4
    INNER = CELL - 2 * PAD
    print(f"\nComputing {n_mats} unique Marso PBR atlas slots ({ATLAS}x{ATLAS}, {GRID}x{GRID} grid, {CELL}px/cell)...")

    mat_uv_box = {}  # mat_key -> (u0, v0, du, dv)
    atlas_entries = []
    for idx, mk in enumerate(mat_keys):
        r, c = divmod(idx, GRID)
        x0, y0 = c * CELL, r * CELL
        u0 = (x0 + PAD + 0.5) / ATLAS
        v0 = (y0 + PAD + 0.5) / ATLAS
        du = (INNER - 1.0) / ATLAS
        dv = (INNER - 1.0) / ATLAS
        mat_uv_box[mk] = (u0, v0, du, dv)
        atlas_entries.append({"key": mk, "col": c, "row": r, "x0": x0, "y0": y0, "maps": mat_bank[mk]})

    with open(ATLAS_SPEC, "w") as f:
        json.dump({"atlas": ATLAS, "grid": GRID, "cell": CELL, "pad": PAD, "inner": INNER, "entries": atlas_entries}, f, indent=2)
    print(f"Saved atlas spec -> {ATLAS_SPEC}")

    # Pass 3: Instantiate all 30 grounded props in Room 1 & Room 2 world coordinates and export scene03_cottage_props.hmesh!
    verts_out = []
    tris_out = []
    v_idx = 0

    for slug, rkey, room_tag, pos_loc, yaw_deg, sc, tx_deg, ty_deg, _, ao_base in PLACEMENTS:
        if slug not in prop_cache:
            continue
        M_room = M_r1 if rkey == "r1" else M_r2
        # Build rotation + scale in orthogonal space first, compute grounded Z offset after tilt so tilted items never sink!
        R_prop = (
            Matrix.Rotation(math.radians(yaw_deg), 4, "Z")
            @ Matrix.Rotation(math.radians(ty_deg), 4, "Y")
            @ Matrix.Rotation(math.radians(tx_deg), 4, "X")
            @ Matrix.Scale(sc, 4)
        )
        # Re-ground after any tilt (e.g. G-clamp / spring clamp laid flat on bench, plate leaned upright!)
        z_min_t = 1e9
        for _, tlist in prop_cache[slug]:
            for tri in tlist:
                for co, _, _ in tri:
                    p_t = R_prop @ Vector(co)
                    if p_t.z < z_min_t:
                        z_min_t = p_t.z
        # Map room local anchor pos_loc into world space (using M_room translation without shearing the prop!)
        anchor_w = M_room @ Vector(pos_loc)
        # Align prop +X with room wall direction uB_h (pure rigid rotation — NEVER shears a scanned mug or boot!)
        uB = Vector((M_room[0][0], M_room[1][0], 0.0)).normalized()
        uP = Vector((-uB.y, uB.x, 0.0))  # exact orthogonal +Y in horizontal plane!
        M_rigid = Matrix((
            (uB.x, uP.x, 0.0, anchor_w.x),
            (uB.y, uP.y, 0.0, anchor_w.y),
            (0.0,  0.0,  1.0, anchor_w.z - z_min_t),
            (0.0,  0.0,  0.0, 1.0),
        ))
        M_tot = M_rigid @ R_prop
        N_mat = M_tot.to_3x3().inverted().transposed()

        for mk, tlist in prop_cache[slug]:
            u0, v0, du, dv = mat_uv_box[mk]
            for tri in tlist:
                t_idx = []
                for co, nrm, (u, v) in tri:
                    pw = M_tot @ Vector(co)
                    nw = (N_mat @ Vector(nrm)).normalized()
                    # Subtle vertical contact AO gradient (darker right where prop touches wood/stone bench!)
                    h_rel = max(0.0, (pw.z - anchor_w.z))
                    ao_v = ao_base * (0.72 + 0.28 * min(h_rel / 0.10, 1.0))
                    au = u0 + u * du
                    av = v0 + v * dv
                    verts_out.append((pw.x, pw.y, pw.z, nw.x, nw.y, nw.z, au, av, room_tag, ao_v, 1.0, 0.0))
                    t_idx.append(v_idx)
                    v_idx += 1
                tris_out.append(t_idx)

    verts_raw = np.array(verts_out, dtype="<f4")
    tris_raw = np.array(tris_out, dtype="<u4")
    # Exact 48-byte full-record deduplication (preserves UV seams, normals, room_tag, and per-vertex AO bit-for-bit)
    rec_view = verts_raw.view(np.dtype((np.void, verts_raw.strides[0]))).ravel()
    _, first_idx, inv_idx = np.unique(rec_view, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order), dtype=np.int64)
    verts_dedup = verts_raw[first_idx[order]]
    tris_dedup = remap[inv_idx[tris_raw.ravel()]].astype("<u4").reshape(-1, 3)

    out_path = f"{OUT_DIR}/scene03_cottage_props.hmesh"
    nv, nt = len(verts_dedup), len(tris_dedup)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sIII", b"HMSH", 1, nv, nt))
        f.write(verts_dedup.tobytes())
        f.write(tris_dedup.tobytes())
    print(f"Exported Marso Scanned Props -> {out_path} ({nv:,} unique verts from {len(verts_raw):,}, {nt:,} tris, {os.path.getsize(out_path)/1024/1024:.2f} MB)")


def pack_props_pbr_atlas():
    with open(ATLAS_SPEC) as f:
        spec = json.load(f)
    ATLAS, INNER, PAD = spec["atlas"], spec["inner"], spec["pad"]
    p_alb = Image.new("RGB", (ATLAS, ATLAS), (128, 128, 128))
    p_nrm = Image.new("RGB", (ATLAS, ATLAS), (128, 128, 255))
    p_orm = Image.new("RGB", (ATLAS, ATLAS), (255, 180, 0))

    for ent in spec["entries"]:
        m = ent["maps"]
        bc = tuple(int(max(0, min(255, round(x * 255)))) for x in m["base_col"])
        rv = int(max(0, min(255, round(m["rough_val"] * 255))))
        mv = int(max(0, min(255, round(m["met_val"] * 255))))
        im_a = load_rgb(m["alb"], INNER, bc)
        im_n = load_rgb(m["nrm"], INNER, (128, 128, 255))
        im_r = load_gray(m["rgh"], INNER, rv)
        im_m = load_gray(m["met"], INNER, mv)
        im_ao = Image.new("L", (INNER, INNER), 255)
        im_orm = Image.merge("RGB", (im_ao, im_r, im_m))
        p_alb.paste(pad_cell(im_a, INNER, PAD), (ent["x0"], ent["y0"]))
        p_nrm.paste(pad_cell(im_n, INNER, PAD), (ent["x0"], ent["y0"]))
        p_orm.paste(pad_cell(im_orm, INNER, PAD), (ent["x0"], ent["y0"]))

    p_alb.save(f"{OUT_DIR}/cottage_props_alb.jpg", quality=92, subsampling=0)
    p_nrm.save(f"{OUT_DIR}/cottage_props_nrm.jpg", quality=92, subsampling=0)
    p_orm.save(f"{OUT_DIR}/cottage_props_orm.jpg", quality=92, subsampling=0)
    print(f"Exported Marso Props PBR Atlas ({len(spec['entries'])} real scanned materials) -> {OUT_DIR}/cottage_props_{{alb,nrm,orm}}.jpg")
    return p_alb


def main():
    if IN_BLENDER:
        build_marso_props_hmesh_and_atlas()
    else:
        arch_alb = build_architectural_pbr_atlas()
        props_alb = pack_props_pbr_atlas()
        a1 = arch_alb.resize((1024, 512), Image.LANCZOS)
        a2 = props_alb.resize((1024, 1024), Image.LANCZOS)
        sheet = Image.new("RGB", (1024, 1548), (20, 22, 26))
        sheet.paste(a1, (0, 0))
        sheet.paste(a2, (0, 524))
        sheet.save(f"{STUDY_DIR}/pbr_atlases_check.png")
        print(f"Saved PBR atlas inspection sheet -> {STUDY_DIR}/pbr_atlases_check.png")


if __name__ == "__main__":
    main()
