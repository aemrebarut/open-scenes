#!/usr/bin/env python3
"""Build Highland-calibrated 3D Quixel surface props (moss cushions, ledge moss,
fallen spruce branches) AND bake the 512x512 multi-bounce `botany_ground_ao.png`
contact-shadow & color-bleed map for Scene 03 Step 3A assembly.

Assets packed from scenes/03-forest-house/quixel_refs/:
  - icelandic_moss_clusters (4 distinct sculpted 3D moss pillows: moss_cushion_0..3)
  - nordic_ledge_moss       (draping 3D ledge moss pillow: ledge_moss_0)
  - common_spruce_branch    (fallen 3D conifer branch litter: spruce_branch_0)

Outputs in scenes/03-forest-house/terrain/surface_props/:
  - <name>.smesh            : binary (magic "SMSH", ver=1, nv, nt, verts[8*f32], tris[3*u32])
  - <mat>_alb.jpg, _nrm.png, _orm.png (1024x1024 wet Highland calibrated)
  - props_manifest.json     : mesh metadata + ~95 grounded instances with terrain normal tilt

And in scenes/03-forest-house/terrain/:
  - botany_ground_ao.png    : 512x512 RGBA (R=plant contact AO, G=green bounce weight,
                              B=russet bounce weight, A=255 always -> zero premul loss!)
"""
import colorsys
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
QUIXEL_DIR = ROOT / "scenes/03-forest-house/quixel_refs"
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
OUT_DIR = TER_DIR / "surface_props"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SZ = (1024, 1024)


def read_gltf_mesh(gltf_path: Path, mesh_idx: int, target_width_m: float | None = None,
                   pos_scale: float = 0.01, force_yup: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (pos, nrm, uv, tris) in Z-up meters, seated cleanly at z=0 with mean(nrm.z) > 0."""
    g = json.loads(gltf_path.read_text())
    bin_path = gltf_path.parent / g["buffers"][0]["uri"]
    buf = bin_path.read_bytes()

    def acc(idx: int) -> np.ndarray:
        a = g["accessors"][idx]
        bv = g["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        arr = np.frombuffer(buf, dtype=dt, count=a["count"] * k, offset=off).copy()
        return arr.reshape(a["count"], k) if k > 1 else arr

    prim = g["meshes"][mesh_idx]["primitives"][0]
    pos = acc(prim["attributes"]["POSITION"]).astype(np.float64) * pos_scale
    nrm = acc(prim["attributes"]["NORMAL"]).astype(np.float64)
    uv = acc(prim["attributes"]["TEXCOORD_0"]).astype(np.float32)
    tris = acc(prim["indices"]).astype(np.uint32).reshape(-1, 3)

    if force_yup:
        # Standard glTF Y-up (+Y up) -> Blender/Scene Z-up (+Z up): (x, -z, y) preserves right-handed winding!
        pos = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], axis=-1)
        nrm = np.stack([nrm[:, 0], -nrm[:, 2], nrm[:, 1]], axis=-1)
    else:
        # Quixel non-UE meshes have their up-surface along -Z or +Y; orient so mean(nrm) points strictly +Z!
        mean_n = nrm.mean(axis=0)
        dom = int(np.argmax(np.abs(mean_n)))
        sgn = 1.0 if mean_n[dom] >= 0.0 else -1.0
        if dom == 2 and sgn < 0:
            pos = np.stack([pos[:, 0], -pos[:, 1], -pos[:, 2]], axis=-1)
            nrm = np.stack([nrm[:, 0], -nrm[:, 1], -nrm[:, 2]], axis=-1)
        elif dom == 1:
            if sgn > 0:
                pos = np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], axis=-1)
                nrm = np.stack([nrm[:, 0], -nrm[:, 2], nrm[:, 1]], axis=-1)
            else:
                pos = np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], axis=-1)
                nrm = np.stack([nrm[:, 0], nrm[:, 2], -nrm[:, 1]], axis=-1)
        elif dom == 0:
            if sgn > 0:
                pos = np.stack([-pos[:, 2], pos[:, 1], pos[:, 0]], axis=-1)
                nrm = np.stack([-nrm[:, 2], nrm[:, 1], nrm[:, 0]], axis=-1)
            else:
                pos = np.stack([pos[:, 2], pos[:, 1], -pos[:, 0]], axis=-1)
                nrm = np.stack([nrm[:, 2], nrm[:, 1], -nrm[:, 0]], axis=-1)

    # Center XY and seat base slightly embedded (-0.015 m) so cushions hug curved slopes cleanly!
    cx = 0.5 * (pos[:, 0].min() + pos[:, 0].max())
    cy = 0.5 * (pos[:, 1].min() + pos[:, 1].max())
    z0 = float(np.percentile(pos[:, 2], 4))
    pos[:, 0] -= cx
    pos[:, 1] -= cy
    pos[:, 2] -= z0

    if target_width_m is not None:
        cur_w = max(pos[:, 0].max() - pos[:, 0].min(), pos[:, 1].max() - pos[:, 1].min(), 1e-4)
        sc = target_width_m / cur_w
        pos *= sc

    # Re-normalize normals
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = nrm / np.maximum(nlen, 1e-6)
    return pos.astype(np.float32), nrm.astype(np.float32), uv.astype(np.float32), tris


def write_smesh(path: Path, pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tris: np.ndarray):
    nv = len(pos)
    nt = len(tris)
    verts = np.concatenate([pos, nrm, uv], axis=-1).astype("<f4")
    with open(path, "wb") as f:
        f.write(struct.pack("<4s3I", b"SMSH", 1, nv, nt))
        f.write(verts.tobytes())
        f.write(tris.astype("<u4").tobytes())


def calibrate_surface_material(folder: Path, prefix: str, mode: str) -> dict:
    alb_p = sorted((folder / "Textures").glob("*_B.png"))[0]
    nrm_p = sorted((folder / "Textures").glob("*_N.png"))[0]
    orm_p = sorted((folder / "Textures").glob("*_ORM.png"))[0]

    alb = np.asarray(Image.open(alb_p).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    nrm = np.asarray(Image.open(nrm_p).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    orm = np.asarray(Image.open(orm_p).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]

    if mode == "moss":
        # Calibrate to plate.jpg's velvety wet Highland olive-emerald cushion moss:
        # mean sRGB ~(46, 62, 34), hue ~84°, sat ~0.44, velvety wet sheen!
        desat = lum[:, :, None] * 0.46 + lin * 0.54
        out_lin = np.empty_like(lin)
        out_lin[:, :, 0] = desat[:, :, 0] * 0.34
        out_lin[:, :, 1] = desat[:, :, 1] * 0.62
        out_lin[:, :, 2] = (desat[:, :, 2] * 0.34 + lum * 0.11) * 0.44
        rough = np.clip(orm[:, :, 1] * 0.44 + 0.08, 0.24, 0.58)
        ao = np.clip(orm[:, :, 0], 0.25, 1.0)
    else:
        # Fallen wet Scottish spruce branch & bark/needle debris: damp dark peat-brown & dark pine needles
        green_w = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.96) * 10.0, 0.0, 1.0)
        desat = lum[:, :, None] * 0.48 + lin * 0.52
        out_lin = np.empty_like(lin)
        out_lin[:, :, 0] = desat[:, :, 0] * (0.48 - 0.14 * green_w)
        out_lin[:, :, 1] = desat[:, :, 1] * (0.42 + 0.08 * green_w)
        out_lin[:, :, 2] = desat[:, :, 2] * 0.36 + lum * 0.03
        rough = np.clip(orm[:, :, 1] * 0.52 + 0.10, 0.22, 0.66)
        ao = np.clip(orm[:, :, 0], 0.25, 1.0)

    out_srgb = np.power(np.clip(out_lin, 0.0, 1.0), 1.0 / 2.2)
    out_orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)

    o_alb = OUT_DIR / f"{prefix}_alb.jpg"
    o_nrm = OUT_DIR / f"{prefix}_nrm.png"
    o_orm = OUT_DIR / f"{prefix}_orm.png"
    Image.fromarray(np.round(out_srgb * 255).astype(np.uint8)).save(o_alb, quality=90)
    Image.fromarray(np.round(nrm * 255).astype(np.uint8)).save(o_nrm, optimize=True)
    Image.fromarray(np.round(out_orm * 255).astype(np.uint8)).save(o_orm, optimize=True)

    m = out_srgb.mean(axis=(0, 1)) * 255.0
    h, s, _ = colorsys.rgb_to_hsv(*(m / 255.0))
    print(f"  Mat {prefix:18s}: mean=({m[0]:5.1f},{m[1]:5.1f},{m[2]:5.1f}) hue={h*360:5.1f}° sat={s:.2f} rough={rough.mean():.3f}")
    return {
        "albedo": str(o_alb.relative_to(ROOT)),
        "normal": str(o_nrm.relative_to(ROOT)),
        "orm": str(o_orm.relative_to(ROOT)),
    }


def calibrate_polyhaven_rock_material(folder: Path, prefix: str) -> dict:
    """Calibrate real 2K Poly Haven photogrammetric mossy granite rock PBR to wet Scottish Highland overcast slate-granite + damp olive moss."""
    alb_p = sorted((folder / "textures").glob("*_diff_*.jpg"))[0]
    nrm_p = sorted((folder / "textures").glob("*_nor_gl_*.jpg"))[0]
    rgh_p = sorted((folder / "textures").glob("*_rough_*.jpg"))[0]

    alb = np.asarray(Image.open(alb_p).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    nrm = np.asarray(Image.open(nrm_p).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    rgh = np.asarray(Image.open(rgh_p).convert("L").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    # Detect natural mossy patches (higher G/R) vs bare granite rock!
    moss_w = np.clip((lin[:, :, 1] / np.maximum(lin[:, :, 0], 1e-4) - 0.82) / 0.26, 0.0, 1.0)
    # Cool wet Highland slate-granite tone (matches wet croft stone walls!) + deep wet Highland olive moss
    slate = np.stack([lum * 0.60, lum * 0.64, lum * 0.66], axis=-1)
    moss_c = np.stack([lum * 0.42, lum * 0.76, lum * 0.30], axis=-1)
    out_lin = slate * (1.0 - moss_w[:, :, None] * 0.82) + moss_c * (moss_w[:, :, None] * 0.82)
    # Slight damp-rock darkening for wet Scottish rain realism
    out_lin = np.clip(out_lin * 0.68, 0.008, 0.35)

    # Synthesize micro-crevice AO from scanned albedo luminance + normal z tilt (deep crevices stay dark!)
    nz = np.clip(nrm[:, :, 2] * 2.0 - 1.0, 0.0, 1.0)
    ao = np.clip(0.45 + 0.42 * np.clip(lum / max(float(np.percentile(lum, 85)), 0.05), 0.0, 1.0) + 0.13 * nz, 0.32, 1.0)
    # Wet rain-slick granite micro-roughness (0.40..0.72) vs velvety damp moss (0.74..0.88)
    rough = np.clip((rgh * 0.50 + 0.28) * (1.0 - moss_w) + (rgh * 0.26 + 0.66) * moss_w, 0.38, 0.88)

    out_srgb = np.power(np.clip(out_lin, 0.0, 1.0), 1.0 / 2.2)
    out_orm = np.stack([ao, rough, np.zeros_like(ao)], axis=-1)
    o_alb = OUT_DIR / f"{prefix}_alb.jpg"
    o_nrm = OUT_DIR / f"{prefix}_nrm.png"
    o_orm = OUT_DIR / f"{prefix}_orm.png"
    Image.fromarray(np.round(out_srgb * 255).astype(np.uint8)).save(o_alb, quality=92)
    Image.fromarray(np.round(nrm * 255).astype(np.uint8)).save(o_nrm, optimize=True)
    Image.fromarray(np.round(out_orm * 255).astype(np.uint8)).save(o_orm, optimize=True)
    m = out_srgb.mean(axis=(0, 1)) * 255.0
    print(f"  Mat {prefix:18s}: mean=({m[0]:5.1f},{m[1]:5.1f},{m[2]:5.1f}) rough={rough.mean():.3f} ao={ao.mean():.3f}")
    return {
        "albedo": str(o_alb.relative_to(ROOT)),
        "normal": str(o_nrm.relative_to(ROOT)),
        "orm": str(o_orm.relative_to(ROOT)),
    }


def main():
    print("=== Building Highland 3D Quixel Surface Props & Botanical Ground AO ===")
    meta = json.loads((TER_DIR / "terrain_meta.json").read_text())
    scatter = json.loads((TER_DIR / "biome_scatter.json").read_text())

    # Load terrain heightfield & normals from terrain_pack.bin so every prop seats 100% flush!
    raw = (TER_DIR / "terrain_pack.bin").read_bytes()
    magic, nx, ny, nv, nt, ox, oy, ex, ey = struct.unpack_from("<4s4I4f", raw, 0)
    assert magic == b"TER1"
    verts = np.frombuffer(raw, dtype=np.float32, count=nv * 8, offset=36).reshape(ny, nx, 8)

    def sample_terrain(x: float, y: float) -> tuple[float, np.ndarray]:
        fx = np.clip((x - ox) / ex * (nx - 1), 0.0, nx - 1.001)
        fy = np.clip((y - oy) / ey * (ny - 1), 0.0, ny - 1.001)
        ix, iy = int(fx), int(fy)
        tx, ty = fx - ix, fy - iy
        v00, v10 = verts[iy, ix], verts[iy, ix + 1]
        v01, v11 = verts[iy + 1, ix], verts[iy + 1, ix + 1]
        v = (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty
        nrm = v[3:6].astype(np.float64)
        nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
        return float(v[2]), nrm

    splat = np.asarray(Image.open(TER_DIR / "splat_rgba.png").convert("RGBA"), dtype=np.float32) / 255.0
    wet_ao = np.asarray(Image.open(TER_DIR / "wet_ao_rgba.png").convert("RGBA"), dtype=np.float32) / 255.0
    sh, sw, _ = splat.shape

    def sample_splat(x: float, y: float):
        u = int(np.clip((x - ox) / ex * (sw - 1), 0, sw - 1))
        v = int(np.clip((y - oy) / ey * (sh - 1), 0, sh - 1))
        r, g, b = splat[v, u, 0], splat[v, u, 1], splat[v, u, 2]
        duff = max(1.0 - r - g - b, 0.0)
        return duff, r, g, b, wet_ao[v, u, 1]  # duff, russet, moss, track, puddle

    # 1. Calibrate 3 Quixel surface materials + Photogrammetric Highland Mossy Boulder PBR!
    ROCK_DIR = ROOT / "scenes/03-forest-house/assets/polyhaven_rocks/rock_moss_set_01"
    mats = {
        "icelandic_moss": calibrate_surface_material(QUIXEL_DIR / "icelandic_moss_clusters", "icelandic_moss_hl", "moss"),
        "nordic_moss":    calibrate_surface_material(QUIXEL_DIR / "nordic_ledge_moss", "nordic_moss_hl", "moss"),
        "spruce_branch":  calibrate_surface_material(QUIXEL_DIR / "common_spruce_branch", "spruce_branch_hl", "branch"),
        "highland_rock":  calibrate_polyhaven_rock_material(ROCK_DIR, "highland_rock_hl"),
    }

    # 2. Pack 6 distinct sculpted 3D Quixel meshes + 2 real photogrammetric mossy Highland granite boulders!
    mesh_specs = [
        ("moss_cushion_0",    QUIXEL_DIR / "icelandic_moss_clusters/sjBby_tier_1.gltf", 0, "icelandic_moss", 0.72, 0.01, False),
        ("moss_cushion_1",    QUIXEL_DIR / "icelandic_moss_clusters/sjBby_tier_1.gltf", 1, "icelandic_moss", 0.85, 0.01, False),
        ("moss_cushion_2",    QUIXEL_DIR / "icelandic_moss_clusters/sjBby_tier_1.gltf", 2, "icelandic_moss", 1.15, 0.01, False),
        ("moss_cushion_3",    QUIXEL_DIR / "icelandic_moss_clusters/sjBby_tier_1.gltf", 4, "icelandic_moss", 0.78, 0.01, False),
        ("ledge_moss_0",      QUIXEL_DIR / "nordic_ledge_moss/tlnvecpfa_tier_1.gltf",   0, "nordic_moss",    1.35, 0.01, False),
        ("spruce_branch_0",   QUIXEL_DIR / "common_spruce_branch/uehjadvfa_tier_1.gltf",0, "spruce_branch",  0.95, 0.01, False),
        ("highland_boulder_0",ROCK_DIR / "rock_moss_set_01_2k.gltf",                    5, "highland_rock",  1.65, 1.00, True),
        ("highland_boulder_1",ROCK_DIR / "rock_moss_set_01_2k.gltf",                    2, "highland_rock",  0.74, 1.00, True),
    ]
    meshes_meta = {}
    for name, gpath, midx, mat_key, target_w, p_sc, f_yup in mesh_specs:
        pos, nrm, uv, tris = read_gltf_mesh(gpath, midx, target_width_m=target_w, pos_scale=p_sc, force_yup=f_yup)
        out_p = OUT_DIR / f"{name}.smesh"
        write_smesh(out_p, pos, nrm, uv, tris)
        h_m = float(pos[:, 2].max() - pos[:, 2].min())
        print(f"  Mesh {name:16s}: {len(pos):4d}v / {len(tris):5d}t | w={target_w:.2f}m h={h_m:.2f}m mean_nz={nrm[:,2].mean():.2f}")
        meshes_meta[name] = {
            "smesh": str(out_p.relative_to(ROOT)),
            "material": mat_key,
            "n_verts": int(len(pos)),
            "n_tris": int(len(tris)),
            "width_m": target_w,
            "height_m": round(h_m, 3),
        }

    # 3. Ground ~95 organic 3D moss pillows & fallen spruce branches across foreground & clearing!
    rng = np.random.default_rng(303)
    instances = []
    # 3A. Moss collars right around the 4 left Sitka trunks (matching plate.jpg mossy root hummocks!)
    for tr in meta["trunks_w"]:
        tx, ty, _ = tr["base_w"]
        rad = tr["radius_base_m"]
        for k in range(4):
            ang = k * (math.pi * 0.5) + float(rng.uniform(-0.35, 0.35))
            dist = rad + float(rng.uniform(0.18, 0.65))
            x, y = tx + math.cos(ang) * dist, ty + math.sin(ang) * dist
            z, n = sample_terrain(x, y)
            pk = f"moss_cushion_{int(rng.integers(0, 4))}"
            instances.append({
                "prop": pk, "pos": [round(x, 3), round(y, 3), round(z - 0.02, 3)],
                "nrm": [round(float(c), 4) for c in n],
                "scale": round(float(rng.uniform(0.75, 1.25)), 3),
                "yaw": round(float(rng.uniform(0, 2 * math.pi)), 3),
            })

    # 3B. Lush living 3D moss carpet across foreground banks, mossy mounds, track verges & cottage edges!
    # Favor lightweight sculpted moss_cushion_0/1/2/3 (~1-2.8k tris) over heavy 12k-tri ledge_moss_0 so we keep 55-60 FPS!
    c_corners = np.array(meta["cottage"]["main_corners_w"], dtype=np.float64)
    c_ctr = c_corners[:, :2].mean(axis=0)
    ws_corners = np.array(meta["cottage"]["workshop_corners_w"], dtype=np.float64)
    ws_fl = ws_corners[3, :2]
    ws_fr = ws_corners[2, :2]
    ws_u = ws_fr - ws_fl
    ws_u /= max(float(np.linalg.norm(ws_u)), 1e-6)
    ws_n = np.array([ws_u[1], -ws_u[0]], dtype=np.float64)
    if ws_n[1] > 0.0:
        ws_n = -ws_n

    def in_firewood_or_ws(x: float, y: float) -> bool:
        dx, dy = x - ws_fl[0], y - ws_fl[1]
        s_w = dx * ws_u[0] + dy * ws_u[1]
        d_w = dx * ws_n[0] + dy * ws_n[1]
        # Exclude workshop footprint (d_w < 0) AND firewood rick pad right in front of workshop wall!
        return (-0.4 <= s_w <= 6.1 and -3.6 <= d_w <= 1.25)

    moss_names = ["moss_cushion_0", "moss_cushion_1", "moss_cushion_2", "moss_cushion_3"]
    ledge_used = 0
    for _ in range(1800):
        if len(instances) >= 134:
            break
        y = float(oy + 0.8 + (rng.uniform(0, 1) ** 1.30) * 19.5)
        x = float(rng.uniform(-14.5, 11.5))
        if abs(x) > y * 1.12 + 2.5:
            continue
        duff, rus, moss, trk, pud = sample_splat(x, y)
        if trk > 0.18 or pud > 0.10:
            continue
        prob = np.clip(0.16 + 1.20 * moss + 0.48 * duff - 0.88 * trk, 0.0, 1.0)
        if rng.uniform(0, 1) > prob:
            continue
        if math.hypot(x - c_ctr[0], y - c_ctr[1]) < 4.8 or in_firewood_or_ws(x, y):
            continue
        z, n = sample_terrain(x, y)
        if n[2] < 0.76:
            continue
        if ledge_used < 6 and rng.uniform(0, 1) < 0.08:
            pk = "ledge_moss_0"; ledge_used += 1
        else:
            pk = moss_names[int(rng.integers(0, len(moss_names)))]
        sc = float(rng.uniform(0.60, 1.32)) if pk != "ledge_moss_0" else float(rng.uniform(0.70, 1.18))
        instances.append({
            "prop": pk, "pos": [round(x, 3), round(y, 3), round(z - 0.025, 3)],
            "nrm": [round(float(c), 4) for c in n],
            "scale": round(sc, 3),
            "yaw": round(float(rng.uniform(0, 2 * math.pi)), 3),
        })

    # 3B-ii. Moss pillows draping the mossy knoll immediately behind the workshop right eave!
    knoll_added = 0
    for _ in range(180):
        if knoll_added >= 16:
            break
        x = float(rng.uniform(9.8, 19.5))
        y = float(rng.uniform(16.8, 26.5))
        if in_firewood_or_ws(x, y):
            continue
        z, n = sample_terrain(x, y)
        if n[2] < 0.70:
            continue
        pk = moss_names[int(rng.integers(0, len(moss_names)))]
        instances.append({
            "prop": pk, "pos": [round(x, 3), round(y, 3), round(z - 0.025, 3)],
            "nrm": [round(float(c), 4) for c in n],
            "scale": round(float(rng.uniform(0.85, 1.48)), 3),
            "yaw": round(float(rng.uniform(0, 2 * math.pi)), 3),
        })
        knoll_added += 1

    # 3C. Fallen wet Sitka spruce branches & twigs under the left forest & foreground duff
    branch_count = 0
    for _ in range(700):
        if branch_count >= 24:
            break
        y = float(oy + 1.0 + (rng.uniform(0, 1) ** 1.15) * 15.5)
        x = float(rng.uniform(-13.0, 7.5))
        duff, rus, moss, trk, pud = sample_splat(x, y)
        if trk > 0.25 or pud > 0.15:
            continue
        if rng.uniform(0, 1) > np.clip(0.18 + 1.0 * duff + 0.45 * rus, 0.0, 1.0):
            continue
        z, n = sample_terrain(x, y)
        instances.append({
            "prop": "spruce_branch_0", "pos": [round(x, 3), round(y, 3), round(z - 0.008, 3)],
            "nrm": [round(float(c), 4) for c in n],
            "scale": round(float(rng.uniform(0.48, 1.05)), 3),
            "yaw": round(float(rng.uniform(0, 2 * math.pi)), 3),
        })
        branch_count += 1

    # 3D. Quixel Root-Collar Moss Pillows & Ledge Moss Wraps hugging all 6 Hero Sitka Trunks & Utility Pole!
    #     (Classic Quixel woodland technique: drapes thick 3D moss cushions into the V-pockets between
    #      snaking surface roots so the trunk-root-ground seam is 100% seamless & organic!)
    hero_meta_path = TER_DIR / "hero_assets/hero_meta.json"
    hero_trunks = []
    if hero_meta_path.exists():
        hmeta = json.loads(hero_meta_path.read_text())
        hero_trunks = hmeta.get("trunks", [])
        for ti, tr in enumerate(hero_trunks):
            bx, by = float(tr["base"][0]), float(tr["base"][1])
            rb = float(tr["r_base"])
            n_wrap = 6 if ti >= 3 else 4
            for wi in range(n_wrap):
                ang = (wi / n_wrap) * 2.0 * math.pi + float(rng.uniform(-0.28, 0.28))
                dist = rb * float(rng.uniform(1.15, 2.35))
                mx, my = bx + math.cos(ang) * dist, by + math.sin(ang) * dist
                mz, mn = sample_terrain(mx, my)
                prop_k = "ledge_moss_0" if wi % 2 == 0 else f"moss_cushion_{wi % 4}"
                sc_m = float(rng.uniform(0.68, 1.12)) if prop_k != "ledge_moss_0" else float(rng.uniform(0.65, 1.02))
                instances.append({
                    "prop": prop_k,
                    "pos": [round(mx, 3), round(my, 3), round(mz - 0.032, 3)],
                    "nrm": [round(float(c), 4) for c in mn],
                    "scale": round(sc_m, 3),
                    "yaw": round(ang + math.pi * 0.5 + float(rng.uniform(-0.4, 0.4)), 3),
                })
        # Also wrap 2 damp moss cushions tightly around the UK utility pole base!
        hpole = hmeta.get("pole")
        if hpole:
            px_p, py_p = float(hpole["base"][0]), float(hpole["base"][1])
            for wi in range(2):
                ang = wi * math.pi + 0.7
                mx, my = px_p + math.cos(ang) * 0.28, py_p + math.sin(ang) * 0.28
                mz, mn = sample_terrain(mx, my)
                instances.append({
                    "prop": f"moss_cushion_{wi % 4}",
                    "pos": [round(mx, 3), round(my, 3), round(mz - 0.028, 3)],
                    "nrm": [round(float(c), 4) for c in mn],
                    "scale": round(float(rng.uniform(0.55, 0.78)), 3),
                    "yaw": round(float(rng.uniform(0, 6.28)), 3),
                })

    # 3E. Grounded Hero Medium-Size Mossy Highland Boulder + Companion Stone + Moss Seam Collar
    #     right on the bare sloped right hillside beside the foreground Sitka sapling (u~0.92, v~0.68)!
    rx0, ry0 = 13.85, 15.85
    rz0, rn0 = sample_terrain(rx0, ry0)
    # Tilt rock naturally ~60% with the hillside slope & embed -0.24 m firmly into earth so ZERO gap!
    n_rock0 = rn0 * 0.60 + np.array([0.0, 0.0, 0.40])
    n_rock0 /= max(float(np.linalg.norm(n_rock0)), 1e-6)
    instances.append({
        "prop": "highland_boulder_0",
        "pos": [round(rx0, 3), round(ry0, 3), round(rz0 - 0.24, 3)],
        "nrm": [round(float(c), 4) for c in n_rock0],
        "scale": 1.00,
        "yaw": 0.48,
    })
    # Smaller companion mossy granite stone tucked beside its uphill-left shoulder
    rx1, ry1 = 13.02, 16.30
    rz1, rn1 = sample_terrain(rx1, ry1)
    n_rock1 = rn1 * 0.65 + np.array([0.0, 0.0, 0.35])
    n_rock1 /= max(float(np.linalg.norm(n_rock1)), 1e-6)
    instances.append({
        "prop": "highland_boulder_1",
        "pos": [round(rx1, 3), round(ry1, 3), round(rz1 - 0.14, 3)],
        "nrm": [round(float(c), 4) for c in n_rock1],
        "scale": 0.96,
        "yaw": 2.15,
    })
    # 5 Quixel moss pillows hugging the exact boulder-earth intersection seam so rock merges organically into slope!
    for mi, (dx_m, dy_m, pk_m, sc_m, dz_m) in enumerate([
        (-0.62, -0.35, "ledge_moss_0",   0.62, -0.02),
        (+0.58, -0.38, "moss_cushion_1", 0.72, -0.02),
        (-0.22, -0.58, "moss_cushion_0", 0.68, -0.02),
        (+0.38, +0.42, "moss_cushion_2", 0.58, -0.02),
        (-0.55, +0.34, "moss_cushion_3", 0.64, -0.02),
    ]):
        mx, my = rx0 + dx_m, ry0 + dy_m
        mz, mn = sample_terrain(mx, my)
        instances.append({
            "prop": pk_m,
            "pos": [round(mx, 3), round(my, 3), round(mz + dz_m, 3)],
            "nrm": [round(float(c), 4) for c in mn],
            "scale": sc_m,
            "yaw": round(mi * 1.25 + 0.3, 3),
        })

    print(f"  Grounded surface props: {len(instances)} (moss cushions/ledges + root-collar wraps + {branch_count} fallen spruce branches)")

    props_manifest = {
        "materials": mats,
        "meshes": meshes_meta,
        "instances": instances,
    }
    (OUT_DIR / "props_manifest.json").write_text(json.dumps(props_manifest, indent=2) + "\n")

    # 4. Bake 512x512 `botany_ground_ao.png` (R=plant contact AO, G=green bounce, B=russet bounce, A=255!)
    # Gives EVERY fern, bracken mound, grass tuft, sapling & moss cushion a genuine soft contact shadow
    # & GI color-bleed footprint on the wet Highland terrain!
    AO_SZ = 512
    gx = np.linspace(ox, ox + ex, AO_SZ, dtype=np.float32)
    gy = np.linspace(oy, oy + ey, AO_SZ, dtype=np.float32)
    GX, GY = np.meshgrid(gx, gy)

    ao_field = np.ones((AO_SZ, AO_SZ), dtype=np.float32)
    grn_bounce = np.zeros((AO_SZ, AO_SZ), dtype=np.float32)
    rus_bounce = np.zeros((AO_SZ, AO_SZ), dtype=np.float32)

    def stamp_disk(cx: float, cy: float, radius_m: float, ao_strength: float, g_w: float, r_w: float):
        # Bound box in pixel indices for ultra-fast stamping!
        r_cut = radius_m * 2.2
        i0 = max(0, int((cx - r_cut - ox) / ex * (AO_SZ - 1)))
        i1 = min(AO_SZ - 1, int((cx + r_cut - ox) / ex * (AO_SZ - 1)) + 1)
        j0 = max(0, int((cy - r_cut - oy) / ey * (AO_SZ - 1)))
        j1 = min(AO_SZ - 1, int((cy + r_cut - oy) / ey * (AO_SZ - 1)) + 1)
        if i1 <= i0 or j1 <= j0:
            return
        d2 = (GX[j0:j1, i0:i1] - cx) ** 2 + (GY[j0:j1, i0:i1] - cy) ** 2
        g = np.exp(-0.5 * d2 / max(radius_m * radius_m, 1e-4))
        ao_field[j0:j1, i0:i1] *= (1.0 - ao_strength * g)
        if g_w > 0:
            grn_bounce[j0:j1, i0:i1] = np.maximum(grn_bounce[j0:j1, i0:i1], g_w * g)
        if r_w > 0:
            rus_bounce[j0:j1, i0:i1] = np.maximum(rus_bounce[j0:j1, i0:i1], r_w * g)

    # Stamp all 532 biome_scatter instances
    for inst in scatter:
        sp = inst["species"]
        x, y, _ = inst["pos"]
        sc = float(inst.get("scale", 1.0))
        if sp == "sitka_sapling":
            stamp_disk(x, y, 1.05 * sc, 0.56, 0.45, 0.0)
        elif sp in ("sitka_spruce", "silver_birch"):
            stamp_disk(x, y, 1.65 * sc, 0.48, 0.25, 0.0)
        elif "giant" in sp:
            stamp_disk(x, y, 0.95 * sc, 0.52, 0.70, 0.0)
        elif "bracken" in sp or "amber" in sp:
            stamp_disk(x, y, 0.65 * sc, 0.42, 0.0, 0.75)
        elif "fern" in sp:
            stamp_disk(x, y, 0.60 * sc, 0.46, 0.65, 0.10 if "common" in sp else 0.0)
        elif "grass" in sp:
            stamp_disk(x, y, 0.36 * sc, 0.30, 0.30, 0.25 if "tundra" in sp else 0.0)
        else:
            stamp_disk(x, y, 0.40 * sc, 0.34, 0.45, 0.15)

    # Stamp deep soft contact shadows around every Hero Sitka Trunk root plate & utility pole!
    for tr in hero_trunks:
        bx, by = float(tr["base"][0]), float(tr["base"][1])
        rb = float(tr["r_base"])
        stamp_disk(bx, by, rb * 3.5, 0.68, 0.38, 0.0)
    if hero_meta_path.exists():
        hpole = json.loads(hero_meta_path.read_text()).get("pole")
        if hpole:
            stamp_disk(float(hpole["base"][0]), float(hpole["base"][1]), 0.55, 0.52, 0.20, 0.0)

    # Stamp all 3D moss cushions & grounded Highland boulders
    for inst in instances:
        x, y, _ = inst["pos"]
        sc = float(inst["scale"])
        if "boulder" in inst["prop"]:
            r_ao = 0.85 if inst["prop"].endswith("_0") else 0.48
            stamp_disk(x, y, r_ao * sc, 0.72, 0.35, 0.0)
        elif "moss" in inst["prop"]:
            stamp_disk(x, y, 0.52 * sc, 0.34, 0.72, 0.0)

    ao_field = np.clip(ao_field, 0.32, 1.0)
    rgba = np.stack([
        np.round(ao_field * 255).astype(np.uint8),
        np.round(np.clip(grn_bounce, 0, 1) * 255).astype(np.uint8),
        np.round(np.clip(rus_bounce, 0, 1) * 255).astype(np.uint8),
        np.full((AO_SZ, AO_SZ), 255, dtype=np.uint8),
    ], axis=-1)
    Image.fromarray(rgba, mode="RGBA").save(TER_DIR / "botany_ground_ao.png", optimize=True)
    print(f"  Baked botany_ground_ao.png (512x512, A=255): AO min={ao_field.min():.2f} mean={ao_field.mean():.2f}")


if __name__ == "__main__":
    main()
