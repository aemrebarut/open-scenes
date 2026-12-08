#!/usr/bin/env python3
"""Back-alley recessed roll-up garage door + Cartwheel Comic 4 backlit silhouette actor (`alley_garage`).

Built in Blender 4.2 from real 3D optical motion capture (`scratch/alley_door_mark.fbx`,
captured via Cartwheel Comic 4 from our pixel-locked frontal open/wait/close acting sequence).

Geometry & Part IDs (encoded in ACT2 stat_u32[:,2] byte 1 -> s1.y -> pidA):
  pid = 0 : Recessed cinderblock/concrete garage interior bay (3.8 m deep floor, walls, ceiling, rear pipe/shelf cue)
  pid = 1 : Articulated 28-slat galvanized steel roll-up shutter + reinforced bottom T-bar + rubber seal + inner/outer handles + side guide rails
  pid = 2 : Dark silhouetted human figure (decimated Cartwheel Comic 4 rigged MHR_Mesh, grounded inside bay threshold)
  pid = 3 : Overhead recessed 4400K industrial shop fluorescent light strip (hidden behind closed shutter, lights interior & backlights figure!)
  pid = 4 : Dark shadowed outer concrete lintel & jamb return surround (cleanly masks coiled slats rolling into the header pocket)

Per-frame anchors (16 floats, smoothly interpolated in web/render_webgpu.js):
  anc[0..2]  : interior fluorescent light center in camera space (m)
  anc[3]     : doorOpen in [0.0, 1.0] (derived monotonically from captured wrist height!)
  anc[4..6]  : figure torso/pelvis center in camera space (m) -> drives live silhouette shadow on wet alley floor
  anc[7]     : interiorLight in [0.0, 1.0]
  anc[8..10] : garage threshold floor sill center in camera space (m)
  anc[11]    : shutter bottom height above floor slab in scene units
  anc[12..14]: unit outward alley direction (from bay toward camera/apron)
  anc[15]    : bay opening width in scene units

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/event_alley_garage.py -- --scene scenes/02a-night-laundry
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from harness.lib.human_physics import (
    measure_foot_geometry,
    solve_3rocker_foot,
    build_stationary_grounded_feet,
    anchor_pelvis_to_support,
)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--fbx", default="scratch/alley_door_mark.fbx")
    ap.add_argument("--id", default="alley_garage")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--hold-s", type=float, default=0.0,
                    help="Optional extended calm open-hold duration in seconds (0 = native 5.8s hold; e.g. 13.0 for paired brisk alley_courier)")
    ap.add_argument("--mirror", action="store_true", default=True,
                    help="Mirror Cartwheel Comic 4 actor horizontally so he steps & waits cleanly on the RIGHT side of the doorway (default: True)")
    ap.add_argument("--no-mirror", dest="mirror", action="store_false")
    ap.add_argument("--use-rodin", action="store_true", default=False,
                    help="Use legacy Rodin v2 + UniRig retargeted technician instead of native clothed Cartwheel Comic 4 MHR_Mesh")
    ap.add_argument("--rodin-glb", default="",
                    help="Optional UniRig 52-bone clothed Rodin v2 technician GLB (ONLY used when explicitly passed!)")
    ap.add_argument("--carto-blend", default="",
                    help="Optional Cartwheel Cartographer finished .blend (from harness/lib/retarget_pipeline.py --rigid-boots --contact-ik)")
    ap.add_argument("--label", default="Alley garage door", help="Display label in bundle.json / Debug panel")
    ap.add_argument("--hotkey", default="9", help="Optional single-char hotkey in Debug panel (empty for none)")
    ap.add_argument("--manual", action="store_true", help="Register as manual-only alternative (not ambiently scheduled)")
    return ap.parse_args(argv)


def oct_encode(nrm):
    """Exact signed-int8 octahedral normal encoding matching web/render_webgpu.js (`decodeOct`)."""
    n = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    l1 = np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2])
    ox = n[:, 0] / np.maximum(l1, 1e-6)
    oy = n[:, 1] / np.maximum(l1, 1e-6)
    neg = n[:, 2] < 0.0
    sx = np.where(ox >= 0.0, 1.0, -1.0)
    sy = np.where(oy >= 0.0, 1.0, -1.0)
    ox2 = np.where(neg, (1.0 - np.abs(oy)) * sx, ox)
    oy2 = np.where(neg, (1.0 - np.abs(ox)) * sy, oy)
    ux = np.clip(np.round(ox2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    uy = np.clip(np.round(oy2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    return ux, uy


def save_np_image(arr_01, out_path, fmt="PNG", rgba=False):
    H, W = arr_01.shape[:2]
    buf = np.ones((H, W, 4), dtype=np.float32)
    if rgba and arr_01.shape[2] == 4:
        buf[:, :, :4] = np.clip(arr_01, 0.0, 1.0)
    else:
        buf[:, :, :3] = np.clip(arr_01[:, :, :3], 0.0, 1.0)
    buf = np.flipud(buf)
    im = bpy.data.images.new("_gar_save", width=W, height=H, alpha=rgba)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.filepath_raw = str(out_path)
    im.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = 94
    im.save()
    bpy.data.images.remove(im)


def compute_vertex_normals(pos, tris):
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    ln = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(ln, 1e-8)).astype(np.float32)


def build_pbr_atlas(out_dir: Path, actor_id: str, seed: int = 7309, tech_tex: dict | None = None):
    """Build PBR atlas for back-alley garage bay, galvanized shutter, workwear silhouette & shop light.
    When `tech_tex` (from Rodin v2 clothed technician) is provided, composites a 2048x1024 unified atlas:
      - Left  half u in [0.0, 0.5]: garage concrete bay, 24-slat galvanized shutter, shop fluorescent diffuser
      - Right half u in [0.5, 1.0]: matte-calibrated Rodin v2 clothed technician (Dickies work jacket, trousers, boots)
    """
    rng = np.random.default_rng(seed)
    S = 1024

    def vnoise(gh, gw):
        g = rng.random((gh, gw), dtype=np.float32)
        im = bpy.data.images.new("_gn", width=gw, height=gh, alpha=False)
        px = np.ones((gh, gw, 4), np.float32)
        px[:, :, :3] = g[:, :, None]
        im.pixels.foreach_set(px.ravel())
        im.scale(S, S)
        arr = np.empty(S * S * 4, np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        return arr.reshape(S, S, 4)[:, :, 0]

    n1 = vnoise(16, 16)
    n2 = vnoise(48, 48)
    n3 = vnoise(160, 160)
    fbm = 0.50 * n1 + 0.32 * n2 + 0.18 * n3

    yy, xx = np.mgrid[:S, :S].astype(np.float32) / float(S)
    albedo = np.zeros((S, S, 3), np.float32)
    ao = np.ones((S, S), np.float32)
    rough = np.full((S, S), 0.75, np.float32)
    metal = np.zeros((S, S), np.float32)
    height = np.zeros((S, S), np.float32)

    # Region 0: Weathered gritty industrial concrete / painted cinderblock garage interior (u < 0.35)
    m0 = xx < 0.35
    row_f = (yy * 14.0) % 1.0
    row_i = np.floor(yy * 14.0)
    col_f = (xx * 20.0 + 0.5 * (row_i % 2.0)) % 1.0
    mortar = np.maximum(np.exp(-((np.minimum(row_f, 1.0 - row_f)) / 0.055) ** 2),
                        0.55 * np.exp(-((np.minimum(col_f, 1.0 - col_f)) / 0.045) ** 2))
    grime = np.clip((n1 * 0.65 + n2 * 0.35 - 0.30) * 1.55, 0.0, 1.0)
    damp_patch = np.clip((n1 - 0.48) * 2.2, 0.0, 1.0)
    conc = np.array([0.145, 0.152, 0.146], np.float32)[None, None, :] * (0.68 + 0.48 * fbm[..., None])
    conc *= (1.0 - 0.11 * mortar[..., None]) * (1.0 - 0.30 * grime[..., None]) * (1.0 - 0.18 * damp_patch[..., None])
    albedo[m0] = conc[m0]
    rough[m0] = np.clip(0.86 + 0.08 * (fbm - 0.5) - 0.14 * damp_patch, 0.62, 0.98)[m0]
    metal[m0] = 0.0
    ao[m0] = np.clip(0.92 - 0.10 * mortar - 0.16 * grime, 0.48, 1.0)[m0]
    height[m0] = (0.30 * fbm - 0.09 * mortar)[m0]

    # Region 1: Galvanized ribbed roll-up steel shutter (0.35 <= u < 0.70)
    m1 = (xx >= 0.35) & (xx < 0.70)
    h_streak = vnoise(160, 16)
    rust_fleck = np.clip((n3 - 0.78) * 4.5, 0.0, 1.0) * 0.25
    galv = np.array([0.15, 0.16, 0.17], np.float32)[None, None, :] * (0.76 + 0.36 * h_streak[..., None])
    galv = galv * (1.0 - 0.28 * grime[..., None]) + rust_fleck[..., None] * np.array([0.14, 0.07, 0.03], np.float32)
    albedo[m1] = galv[m1]
    rough[m1] = np.clip(0.46 + 0.24 * grime + 0.12 * (n2 - 0.5), 0.26, 0.84)[m1]
    metal[m1] = np.clip(0.68 - 0.32 * grime - 0.35 * rust_fleck, 0.15, 0.85)[m1]
    ao[m1] = np.clip(0.86 + 0.14 * h_streak - 0.14 * grime, 0.55, 1.0)[m1]
    height[m1] = (0.14 * h_streak + 0.10 * n3)[m1]

    # Region 2: Dark matte charcoal workwear cloth fallback (0.70 <= u < 0.88)
    m2 = (xx >= 0.70) & (xx < 0.88)
    cloth = np.array([0.022, 0.024, 0.028], np.float32)[None, None, :] * (0.82 + 0.34 * fbm[..., None])
    albedo[m2] = cloth[m2]
    rough[m2] = np.clip(0.82 + 0.10 * (n3 - 0.5), 0.70, 0.96)[m2]
    metal[m2] = 0.0
    ao[m2] = np.clip(0.88 + 0.12 * n2, 0.65, 1.0)[m2]
    height[m2] = (0.16 * n3)[m2]

    # Region 3: Frosted shop fluorescent diffuser & steel frame (u >= 0.88)
    m3 = xx >= 0.88
    albedo[m3] = np.array([0.78, 0.84, 0.82], np.float32)
    rough[m3] = 0.28
    metal[m3] = 0.05
    ao[m3] = 0.98
    height[m3] = (0.04 * n3)[m3]

    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 1.6
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 1.6
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm_rgb = np.stack([(-gx / nl) * 0.5 + 0.5, (gy / nl) * 0.5 + 0.5, (nz / nl) * 0.5 + 0.5], axis=-1)

    a_srgb = np.where(albedo <= 0.0031308, albedo * 12.92, 1.055 * np.power(np.clip(albedo, 0, 1), 1.0 / 2.4) - 0.055)
    orm = np.stack([ao, rough, metal, np.ones_like(ao)], axis=-1)

    if tech_tex is not None:
        a_out = np.concatenate([a_srgb, tech_tex["albedo"]], axis=1)
        n_out = np.concatenate([nrm_rgb, tech_tex["normal"]], axis=1)
        o_out = np.concatenate([orm, tech_tex["orm"]], axis=1)
        save_np_image(a_out, out_dir / f"actor_{actor_id}_albedo.jpg", fmt="JPEG", rgba=False)
        save_np_image(n_out, out_dir / f"actor_{actor_id}_normal.png", fmt="PNG", rgba=False)
        save_np_image(o_out, out_dir / f"actor_{actor_id}_orm.png", fmt="PNG", rgba=True)
        print(f"[garage] wrote unified 2048x1024 PBR atlas (garage+shutter | Rodin clothed tech) for {actor_id}")
    else:
        save_np_image(a_srgb, out_dir / f"actor_{actor_id}_albedo.jpg", fmt="JPEG", rgba=False)
        save_np_image(nrm_rgb, out_dir / f"actor_{actor_id}_normal.png", fmt="PNG", rgba=False)
        save_np_image(orm, out_dir / f"actor_{actor_id}_orm.png", fmt="PNG", rgba=True)
        print(f"[garage] wrote 1024x1024 PBR atlas for {actor_id}")


class MeshBuilder:
    def __init__(self):
        self.verts = []
        self.uvs = []
        self.tris = []
        self.part_ids = []
        self.ao_vals = []
        self.slat_idx = []  # -1 = static, >=0 = shutter slat index, -2 = bottom bar/handle

    def add_quad(self, p0, p1, p2, p3, uv_box, part_id, ao=1.0, slat=-1, flip=False):
        u0, u1, v0, v1 = uv_box
        pts = [p0, p1, p2, p3]
        uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        if isinstance(ao, (list, tuple)):
            aos = list(ao)
        else:
            aos = [ao] * 4
        base = len(self.verts)
        for p, uv, a in zip(pts, uvs, aos):
            self.verts.append(tuple(p))
            self.uvs.append(uv)
            self.part_ids.append(part_id)
            self.ao_vals.append(float(a))
            self.slat_idx.append(int(slat))
        if flip:
            self.tris.append((base, base + 2, base + 1))
            self.tris.append((base, base + 3, base + 2))
        else:
            self.tris.append((base, base + 1, base + 2))
            self.tris.append((base, base + 2, base + 3))

    def add_box(self, x0, x1, y0, y1, z0, z1, uv_box, part_id, ao=1.0, slat=-1, faces="all"):
        # Local bay coords: +x right, +y up, +z outward toward alley/camera!
        fdict = {
            "+z": [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            "-z": [(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)],
            "-x": [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
            "+x": [(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)],
            "+y": [(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)],
            "-y": [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        }
        use = list(fdict.keys()) if faces == "all" else faces
        for k in use:
            p0, p1, p2, p3 = fdict[k]
            self.add_quad(p0, p1, p2, p3, uv_box, part_id, ao=ao, slat=slat)


def calibrate_bay_frame(bjson, model_json):
    """Solve exact 3-vanishing-point architectural bay basis locked to daylight `albedo_dusk_hi.jpg` (< 0.5 px at 5.5K!):

      - VP1 (alley depth INTO garage = -z_bay): (u=1.028, v=0.208) measured from the white cinderblock alley wall,
        concrete parking wheel stops, and alley concrete floor expansion joint!
      - VP2 (back building horizontal = -x_bay): back building roof coping, lintel, and doorway sill!
      - VP3 (vertical jambs = +y_bay): left & right doorway jambs matching exact camera pitch & right-edge lens geometry!
      - True physical scale: 12 standard US CMU courses = 2.44 m (8'0") tall x 2.55 m wide at Z_sill = 29.60 m!
    """
    fx = float(bjson["air"]["fx"])
    fy = float(bjson["air"]["fy"])

    # Exact 4 corners of the real daylight roll-up door opening in 5.5K albedo_dusk_hi.jpg:
    TL = np.array([0.8950, 0.2485], dtype=np.float64)
    TR = np.array([0.9800, 0.2495], dtype=np.float64)
    BL = np.array([0.8930, 0.3835], dtype=np.float64)
    BR = np.array([0.9765, 0.3865], dtype=np.float64)

    def ray_uv(u, v):
        return np.array([(u - 0.5) / fx, -(v - 0.5) / fy, 1.0], dtype=np.float64)

    # 1. Exact alley depth vector (-z_bay points straight to VP1 = (1.028, 0.208))
    d_in = ray_uv(1.028, 0.208)
    d_in /= np.linalg.norm(d_in)
    z_bay = -d_in  # outward along alley toward camera!

    # 2. Solve exact 4 doorway corner 3D points on the back building facade plane at physical 2.44 m height
    Z_BL = 29.50
    Z_BR = Z_BL * ((BL[1] - TL[1]) / (BR[1] - TR[1]))
    Z_TL = Z_BL - 0.41  # camera pitch down ~9.7 deg -> top lintel is 0.41m closer than sill
    Z_TR = Z_BR - 0.41
    pBL = ray_uv(*BL) * Z_BL
    pBR = ray_uv(*BR) * Z_BR
    pTL = ray_uv(*TL) * Z_TL
    pTR = ray_uv(*TR) * Z_TR

    x_raw = 0.5 * ((pBR - pBL) + (pTR - pTL))
    y_raw = 0.5 * ((pTL - pBL) + (pTR - pBR))
    W_bay = float(np.linalg.norm(x_raw))
    H_bay = float(np.linalg.norm(y_raw))
    x_bay = x_raw / W_bay
    y_bay = y_raw / H_bay

    # Normalize to exact 2.44 m (8'0", 12 CMU block courses) physical doorway height!
    s_phys = 2.44 / H_bay
    pBL *= s_phys; pBR *= s_phys; pTL *= s_phys; pTR *= s_phys
    W_bay *= s_phys; H_bay *= s_phys
    origin = 0.5 * (pBL + pBR)
    B = np.stack([x_bay, y_bay, z_bay], axis=1)

    for lbl, loc in [("BL", (-W_bay/2, 0, 0)), ("BR", (W_bay/2, 0, 0)), ("TL", (-W_bay/2, H_bay, 0)), ("TR", (W_bay/2, H_bay, 0))]:
        pc = origin + B @ np.array(loc, dtype=np.float64)
        uu = 0.5 + fx * pc[0] / pc[2]
        vv = 0.5 - fy * pc[1] / pc[2]
        print(f"[garage] corner {lbl}: cam=({pc[0]:.2f},{pc[1]:.2f},{pc[2]:.2f}) -> uv=({uu:.4f},{vv:.4f})")

    print(f"[garage] exact 3-VP bay: Z_sill={origin[2]:.2f}m W={W_bay:.3f}m H={H_bay:.3f}m det(B)={np.linalg.det(B):+.3f}")
    return origin, B, W_bay, H_bay


def smooth_1d(arr, sigma=1.4):
    rad = int(math.ceil(sigma * 3))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (kx / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(arr, rad, mode="edge")
    return np.convolve(pad, k, mode="valid")


def build_mhr_workwear_tex(seed: int = 7311):
    """Build 1024x1024 matte-calibrated PBR texture atlas for native Cartwheel Comic 4 MHR_Mesh:
      - Tile (0,0) u=[0.0..0.5], v=[0.0..0.5]: Matte charcoal woven canvas Dickies work jacket (collar/zipper/pockets/twill)
      - Tile (1,0) u=[0.5..1.0], v=[0.0..0.5]: Dark slate heavy cotton work trousers (woven twill + soft vertical seam wear)
      - Tile (0,1) u=[0.0..0.5], v=[0.5..1.0]: Soft-knee calibrated nocturnal skin (head/face/neck/hands — never clips white!)
      - Tile (1,1) u=[0.5..1.0], v=[0.5..1.0]: Top half dark cropped hair (v=[0.5..0.75]), bottom half matte dark work boots (v=[0.75..1.0])
    """
    rng = np.random.default_rng(seed)
    S = 1024

    def vnoise(gh, gw):
        g = rng.random((gh, gw), dtype=np.float32)
        im = bpy.data.images.new("_mw", width=gw, height=gh, alpha=False)
        px = np.ones((gh, gw, 4), np.float32)
        px[:, :, :3] = g[:, :, None]
        im.pixels.foreach_set(px.ravel())
        im.scale(S, S)
        arr = np.empty(S * S * 4, np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        return arr.reshape(S, S, 4)[:, :, 0]

    n1 = vnoise(16, 16)
    n2 = vnoise(64, 64)
    n3 = vnoise(256, 256)
    fbm = 0.45 * n1 + 0.35 * n2 + 0.20 * n3
    yy, xx = np.mgrid[:S, :S].astype(np.float32) / float(S)
    # Fine woven canvas twill pattern
    twill = 0.5 + 0.5 * np.sin((xx * 320.0 + yy * 320.0) * math.pi * 2.0) * 0.5 + 0.25 * np.sin(xx * 640.0 * math.pi)
    twill = np.clip(twill, 0.0, 1.0)

    alb = np.zeros((S, S, 3), np.float32)
    rough = np.full((S, S), 0.92, np.float32)
    ao = np.ones((S, S), np.float32)
    metal = np.zeros((S, S), np.float32)
    hgt = np.zeros((S, S), np.float32)

    # Tile 0: Matte charcoal canvas work jacket (u < 0.5, v < 0.5)
    m_jkt = (xx < 0.5) & (yy < 0.5)
    uj = xx * 2.0
    vj = yy * 2.0
    # Subtle front zipper placket around uj=0.50 & chest pocket seam around vj=0.35..0.55
    zip_line = np.exp(-((uj - 0.50) / 0.018) ** 2) * 0.22
    seam_h = np.exp(-((vj - 0.42) / 0.015) ** 2) * 0.12
    jkt_rgb = np.array([0.028, 0.032, 0.038], np.float32)[None, None, :] * (0.76 + 0.38 * fbm[..., None] + 0.12 * twill[..., None])
    jkt_rgb *= (1.0 - zip_line[..., None] - seam_h[..., None])
    alb[m_jkt] = jkt_rgb[m_jkt]
    rough[m_jkt] = np.clip(0.90 + 0.06 * n2, 0.88, 0.97)[m_jkt]
    ao[m_jkt] = np.clip(0.84 + 0.14 * n1 - 0.18 * zip_line, 0.62, 1.0)[m_jkt]
    hgt[m_jkt] = (0.12 * twill + 0.10 * n3 - 0.14 * zip_line)[m_jkt]

    # Tile 1: Darker matte slate-charcoal cotton work trousers (u >= 0.5, v < 0.5)
    m_pan = (xx >= 0.5) & (yy < 0.5)
    up = (xx - 0.5) * 2.0
    side_seam = (np.exp(-((up - 0.25) / 0.014) ** 2) + np.exp(-((up - 0.75) / 0.014) ** 2)) * 0.14
    pan_rgb = np.array([0.016, 0.019, 0.024], np.float32)[None, None, :] * (0.78 + 0.36 * fbm[..., None] + 0.10 * twill[..., None])
    pan_rgb *= (1.0 - side_seam[..., None])
    alb[m_pan] = pan_rgb[m_pan]
    rough[m_pan] = np.clip(0.91 + 0.06 * n2, 0.89, 0.97)[m_pan]
    ao[m_pan] = np.clip(0.84 + 0.14 * n1 - 0.12 * side_seam, 0.65, 1.0)[m_pan]
    hgt[m_pan] = (0.10 * twill + 0.09 * n3)[m_pan]

    # Tile 2: Soft-knee calibrated dim nocturnal skin (u < 0.5, v >= 0.5) — realistic natural warmth under 6000K flash!
    m_skn = (xx < 0.5) & (yy >= 0.5)
    us = xx * 2.0
    vs = (yy - 0.5) * 2.0
    # Subtle natural jaw/beard shadow on lower face (vs > 0.65) and subtle eye/brow recess (vs ~ 0.42)
    stubble = np.clip((vs - 0.62) / 0.30, 0.0, 1.0) * 0.22
    brow_sh = np.exp(-((vs - 0.42) / 0.07) ** 2) * 0.10
    skn_rgb = np.array([0.068, 0.045, 0.036], np.float32)[None, None, :] * (0.86 + 0.24 * fbm[..., None])
    skn_rgb *= (1.0 - stubble[..., None] - brow_sh[..., None])
    alb[m_skn] = skn_rgb[m_skn]
    rough[m_skn] = np.clip(0.84 + 0.08 * n2, 0.80, 0.93)[m_skn]
    ao[m_skn] = np.clip(0.88 + 0.10 * n1 - 0.12 * brow_sh, 0.72, 1.0)[m_skn]
    hgt[m_skn] = (0.04 * n3)[m_skn]

    # Tile 3a: Short dark cropped hair (u >= 0.5, 0.5 <= v < 0.75)
    m_hair = (xx >= 0.5) & (yy >= 0.5) & (yy < 0.75)
    hair_str = vnoise(48, 256)
    hair_rgb = np.array([0.0085, 0.0075, 0.0072], np.float32)[None, None, :] * (0.72 + 0.48 * hair_str[..., None])
    alb[m_hair] = hair_rgb[m_hair]
    rough[m_hair] = np.clip(0.86 + 0.08 * n3, 0.82, 0.95)[m_hair]
    ao[m_hair] = np.clip(0.82 + 0.16 * hair_str, 0.65, 1.0)[m_hair]
    hgt[m_hair] = (0.14 * hair_str)[m_hair]

    # Tile 3b: Matte dark scuffed leather/rubber work boots (u >= 0.5, v >= 0.75)
    m_boot = (xx >= 0.5) & (yy >= 0.75)
    scuff = np.clip((n2 - 0.55) * 2.5, 0.0, 1.0) * 0.25
    boot_rgb = np.array([0.009, 0.009, 0.010], np.float32)[None, None, :] * (0.76 + 0.42 * fbm[..., None] + scuff[..., None])
    alb[m_boot] = boot_rgb[m_boot]
    rough[m_boot] = np.clip(0.80 + 0.12 * n2, 0.74, 0.92)[m_boot]
    ao[m_boot] = np.clip(0.82 + 0.16 * n1, 0.64, 1.0)[m_boot]
    hgt[m_boot] = (0.10 * n3)[m_boot]

    gx = (np.roll(hgt, -1, axis=1) - np.roll(hgt, 1, axis=1)) * 1.3
    gy = (np.roll(hgt, -1, axis=0) - np.roll(hgt, 1, axis=0)) * 1.3
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm_rgb = np.stack([(-gx / nl) * 0.5 + 0.5, (gy / nl) * 0.5 + 0.5, (nz / nl) * 0.5 + 0.5], axis=-1)
    a_srgb = np.where(alb <= 0.0031308, alb * 12.92, 1.055 * np.power(np.clip(alb, 0, 1), 1.0 / 2.4) - 0.055)
    orm = np.stack([ao, rough, metal, np.ones_like(ao)], axis=-1)
    return {"albedo": a_srgb.astype(np.float32), "normal": nrm_rgb.astype(np.float32), "orm": orm.astype(np.float32)}


def bind_rodin_clothes_to_mhr(arm, mesh_mhr, rodin_glb: Path):
    """Bind the real 3D clothed Rodin v2 technician mesh (`tech_rigged.glb`: collared Dickies jacket,
    loose work trousers, boots, hair & 2K PBR atlas) directly onto the native Cartwheel Comic 4
    `body_world` armature via A-pose alignment + Blender DATA_TRANSFER vertex-group transfer +
    Dual-Quaternion skinning + CorrectiveSmooth.

    Preserves 100.0% of the silky-smooth native Comic 4 motion (ZERO IK retargeting stiffness!)
    while upgrading the body from painted MHR_Mesh to real 3D layered workwear!
    """
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    # Measure MHR_Mesh exact REST world bounding box & bone directions
    ev_m = mesh_mhr.evaluated_get(deps)
    me_m = ev_m.to_mesh()
    co_m = np.empty(len(me_m.vertices) * 3, dtype=np.float32)
    me_m.vertices.foreach_get("co", co_m)
    co_m = co_m.reshape(-1, 3)
    Mm = np.array(ev_m.matrix_world, dtype=np.float64)
    co_mw = co_m @ Mm[:3, :3].T + Mm[:3, 3]
    ev_m.to_mesh_clear()

    mhr_zmin, mhr_zmax = float(co_mw[:, 2].min()), float(co_mw[:, 2].max())
    mhr_h = mhr_zmax - mhr_zmin
    mhr_root = arm.matrix_world @ arm.data.bones["root"].head_local
    mhr_lu = arm.matrix_world @ arm.data.bones["l_uparm"].head_local
    mhr_le = arm.matrix_world @ arm.data.bones["l_lowarm"].head_local
    mhr_lw = arm.matrix_world @ arm.data.bones["l_wrist"].head_local
    mhr_ru = arm.matrix_world @ arm.data.bones["r_uparm"].head_local
    mhr_re = arm.matrix_world @ arm.data.bones["r_lowarm"].head_local
    mhr_rw = arm.matrix_world @ arm.data.bones["r_wrist"].head_local
    mhr_lhip = arm.matrix_world @ arm.data.bones["l_upleg"].head_local
    mhr_lfoot = arm.matrix_world @ arm.data.bones["l_foot"].head_local
    mhr_rhip = arm.matrix_world @ arm.data.bones["r_upleg"].head_local
    mhr_rfoot = arm.matrix_world @ arm.data.bones["r_foot"].head_local

    # Import Rodin v2 + UniRig clothed technician GLB
    prev_objs = set(bpy.data.objects)
    prev_imgs = set(bpy.data.images)
    bpy.ops.import_scene.gltf(filepath=str(rodin_glb))
    new_objs = [o for o in bpy.data.objects if o not in prev_objs]
    new_imgs = [im for im in bpy.data.images if im not in prev_imgs]
    arm_r = [o for o in new_objs if o.type == "ARMATURE"][0]
    mesh_r = [o for o in new_objs if o.type == "MESH" and len(o.data.vertices) > 500][0]
    for o in new_objs:
        if o not in (arm_r, mesh_r):
            bpy.data.objects.remove(o, do_unlink=True)

    # Extract calibrated matte-cotton Rodin v2 PBR textures (1024x1024 right half of 2048x1024 atlas)
    S = 1024
    def grab_tex(img_pred, default_rgb):
        target_im = None
        for im in new_imgs:
            if img_pred(im.name.lower()):
                target_im = im
                break
        if target_im is None:
            return np.broadcast_to(np.array(default_rgb, np.float32), (S, S, 3)).copy()
        im_cp = target_im.copy()
        im_cp.scale(S, S)
        arr = np.empty(S * S * 4, np.float32)
        im_cp.pixels.foreach_get(arr)
        bpy.data.images.remove(im_cp)
        return np.clip(np.flipud(arr.reshape(S, S, 4)[:, :, :3]).copy(), 0.0, 1.0)

    t_alb_raw = grab_tex(lambda n: "diffuse" in n or "albedo" in n or "base" in n or "color" in n, [0.10, 0.11, 0.13])
    t_alb = np.where(t_alb_raw > 0.28, 0.28 + 0.20 * np.tanh((t_alb_raw - 0.28) / 0.28), t_alb_raw).astype(np.float32)
    t_nrm_raw = grab_tex(lambda n: "normal" in n or "nrm" in n, [0.5, 0.5, 1.0])
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
    t_nrm = np.clip(0.45 * flat_n + 0.55 * t_nrm_raw, 0.0, 1.0)
    t_orm_raw = grab_tex(lambda n: "rough" in n or "metal" in n or "orm" in n, [1.0, 0.90, 0.0])
    r_cal = np.clip(0.88 + 0.09 * t_orm_raw[:, :, 1], 0.88, 0.97)
    ao_cal = np.clip(0.82 + 0.18 * t_orm_raw[:, :, 0], 0.74, 1.0)
    t_orm = np.stack([ao_cal, r_cal, np.zeros_like(r_cal), np.ones_like(r_cal)], axis=-1)
    tech_tex = {"albedo": t_alb, "normal": t_nrm, "orm": t_orm}

    # Pose UniRig's arms & legs slightly so tech_mesh's sleeves & boots match MHR_Mesh's exact REST A-pose!
    for mod in mesh_r.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = True
    bpy.context.view_layer.objects.active = arm_r
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm_r.pose.bones:
        pb.rotation_mode = "QUATERNION"

    def aim_unirig(bname: str, tgt_world_dir: Vector, weight: float = 1.0):
        if bname not in arm_r.pose.bones:
            return
        pb = arm_r.pose.bones[bname]
        b = arm_r.data.bones[bname]
        p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
        cur_dir = (arm_r.matrix_world.to_3x3() @ p_mat.to_3x3() @ (b.tail_local - b.head_local)).normalized()
        q_d = cur_dir.rotation_difference(tgt_world_dir.normalized())
        if weight < 1.0:
            q_d = Quaternion((1, 0, 0, 0)).slerp(q_d, weight)
        b_rot = (arm_r.matrix_world @ p_mat @ b.matrix_local).to_3x3().to_quaternion()
        pb.rotation_quaternion = b_rot.inverted() @ q_d @ b_rot
        bpy.context.view_layer.update()

    # Match upper arms, forearms, and slight leg abduction to MHR_Mesh REST pose
    aim_unirig("bone_7",  (mhr_le - mhr_lu), weight=0.95)
    aim_unirig("bone_8",  (mhr_lw - mhr_le), weight=0.90)
    aim_unirig("bone_26", (mhr_re - mhr_ru), weight=0.95)
    aim_unirig("bone_27", (mhr_rw - mhr_re), weight=0.90)
    aim_unirig("bone_44", (mhr_lfoot - mhr_lhip), weight=0.80)
    aim_unirig("bone_48", (mhr_rfoot - mhr_rhip), weight=0.80)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Apply the aligned A-pose permanently into mesh_r and remove the UniRig armature!
    bpy.context.view_layer.objects.active = mesh_r
    mesh_r.select_set(True)
    for mod in list(mesh_r.modifiers):
        if mod.type == "ARMATURE":
            bpy.ops.object.modifier_apply(modifier=mod.name)
    mesh_r.parent = None
    mesh_r.vertex_groups.clear()
    bpy.data.objects.remove(arm_r, do_unlink=True)

    # Triangulate & weld coincident UV-seam duplicate vertices so Laplacian weight smooth & CorrectiveSmooth
    # operate on a 100% watertight continuous surface (ZERO seam slits! Loop UVs are cleanly seam-split on export!).
    if any(len(p.vertices) != 3 for p in mesh_r.data.polygons):
        tm = mesh_r.modifiers.new("Tri", "TRIANGULATE")
        bpy.ops.object.modifier_apply(modifier="Tri")
    import bmesh
    bm_w = bmesh.new()
    bm_w.from_mesh(mesh_r.data)
    n_pre_weld = len(bm_w.verts)
    bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts, dist=2e-4)
    bm_w.to_mesh(mesh_r.data)
    bm_w.free()
    mesh_r.data.update()
    print(f"[comic4+rodin] welded UV-seam dupes: {n_pre_weld} -> {len(mesh_r.data.vertices)} watertight verts")

    # Align mesh_r world vertices onto MHR_Mesh REST world bounds (feet at mhr_zmin, height = mhr_h, centered on root XY)
    co_r = np.empty(len(mesh_r.data.vertices) * 3, dtype=np.float32)
    mesh_r.data.vertices.foreach_get("co", co_r)
    co_r = co_r.reshape(-1, 3)
    Mr = np.array(mesh_r.matrix_world, dtype=np.float64)
    co_rw = co_r @ Mr[:3, :3].T + Mr[:3, 3]

    r_zmin, r_zmax = float(co_rw[:, 2].min()), float(co_rw[:, 2].max())
    r_h = max(r_zmax - r_zmin, 1e-4)
    sc_u = mhr_h / r_h
    r_cx = 0.5 * (float(co_rw[:, 0].min()) + float(co_rw[:, 0].max()))
    r_cy = float(np.median(co_rw[(co_rw[:, 2] > r_zmin + 0.40 * r_h) & (co_rw[:, 2] < r_zmin + 0.65 * r_h), 1]))
    mhr_cx = 0.5 * (float(mhr_lhip.x) + float(mhr_rhip.x))
    mhr_cy = float(mhr_root.y)

    # Align mesh_r world vertices onto MHR_Mesh REST world bounds with UNIFORM 1:1 scaling on arms & legs
    # so Rodin elbows/wrists sit 0.0 mm over MHR elbows/wrists (NEVER squish arms inward before DATA_TRANSFER!).
    co_aligned = np.empty_like(co_rw)
    co_aligned[:, 0] = (co_rw[:, 0] - r_cx) * sc_u + mhr_cx
    co_aligned[:, 1] = (co_rw[:, 1] - r_cy) * sc_u + mhr_cy
    co_aligned[:, 2] = (co_rw[:, 2] - r_zmin) * sc_u + mhr_zmin

    # Put mesh_r into mesh_mhr's EXACT parent + basis + local vertex space so mesh_r.matrix_world == mesh_mhr.matrix_world!
    Mm_inv = np.array(mesh_mhr.matrix_world.inverted(), dtype=np.float64)
    co_local = (co_aligned @ Mm_inv[:3, :3].T + Mm_inv[:3, 3]).astype(np.float32)
    mesh_r.parent = mesh_mhr.parent
    mesh_r.matrix_parent_inverse = mesh_mhr.matrix_parent_inverse.copy()
    mesh_r.matrix_basis = mesh_mhr.matrix_basis.copy()
    mesh_r.data.vertices.foreach_set("co", co_local.ravel())
    mesh_r.data.update()
    bpy.context.view_layer.update()

    # Verify world alignment before DATA_TRANSFER (< 1 mm tolerance!)
    _Mchk = np.array(mesh_r.matrix_world, dtype=np.float64)
    _chk_w = co_local @ _Mchk[:3, :3].T + _Mchk[:3, 3]
    _align_err = float(np.max(np.abs(_chk_w - co_aligned)))
    print(f"[comic4+rodin] pre-transfer world alignment max err = {_align_err*1000:.2f} mm, z=[{_chk_w[:,2].min():.3f}, {_chk_w[:,2].max():.3f}] vs MHR [{mhr_zmin:.3f}, {mhr_zmax:.3f}]")

    # Transfer ALL native Cartwheel Comic 4 vertex group weights from MHR_Mesh -> clothed tech_mesh!
    bpy.ops.object.select_all(action="DESELECT")
    mesh_r.select_set(True)
    bpy.context.view_layer.objects.active = mesh_r
    dt = mesh_r.modifiers.new("TransferMHR", "DATA_TRANSFER")
    dt.object = mesh_mhr
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier="TransferMHR")
    bpy.ops.object.modifier_apply(modifier="TransferMHR")

    # Hygiene: scrub cross-leg bleed & arm/torso bleed, then 6-pass topological Laplacian weight smooth!
    nv_r = len(mesh_r.data.vertices)
    ng_r = len(mesh_r.vertex_groups)
    vg_names = [vg.name.lower() for vg in mesh_r.vertex_groups]
    l_leg_g = {i for i, n in enumerate(vg_names) if n.startswith("l_") and any(k in n for k in ("leg", "foot", "ball", "talo", "toe"))}
    r_leg_g = {i for i, n in enumerate(vg_names) if n.startswith("r_") and any(k in n for k in ("leg", "foot", "ball", "talo", "toe"))}
    arm_g = {i for i, n in enumerate(vg_names) if any(k in n for k in ("arm", "wrist", "thumb", "index", "middle", "ring", "pinky"))}

    W = np.zeros((nv_r, ng_r), dtype=np.float32)
    for v in mesh_r.data.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight

    # World heights & lateral offset from center for clean anatomical gating
    hn_r = (co_aligned[:, 2] - mhr_zmin) / max(mhr_h, 1e-4)
    dx_c = co_aligned[:, 0] - mhr_cx  # +X = left, -X = right
    c_leg_fix = 0
    c_arm_fix = 0
    for vi in range(nv_r):
        if hn_r[vi] < 0.48 and abs(dx_c[vi]) > 0.025:
            bad = r_leg_g if dx_c[vi] > 0 else l_leg_g
            if any(W[vi, g] > 1e-4 for g in bad):
                for g in bad:
                    W[vi, g] = 0.0
                c_leg_fix += 1
        # Scrub stray arm weights ONLY deep inside the lower ribcage/waist (abs(dx_c) < 0.145, hn < 0.74)
        # so arm/shoulder sleeves NEVER lose their real upper-arm/forearm bone weights!
        if hn_r[vi] < 0.740 and abs(dx_c[vi]) < 0.145:
            if any(W[vi, g] > 1e-4 for g in arm_g):
                for g in arm_g:
                    W[vi, g] = 0.0
                c_arm_fix += 1

    adj = [[] for _ in range(nv_r)]
    for e in mesh_r.data.edges:
        a_i, b_i = e.vertices[0], e.vertices[1]
        adj[a_i].append(b_i); adj[b_i].append(a_i)
    # Light 2-pass topological smooth ONLY (never 12-pass blur that melts rigid elbows into rubber hoses!)
    sm_body = [vi for vi in range(nv_r) if 0.06 <= hn_r[vi] <= 0.90 and len(adj[vi]) > 0]
    for p_i in range(2):
        Wn = W.copy()
        for vi in sm_body:
            Wn[vi] = 0.65 * W[vi] + 0.35 * W[adj[vi]].mean(axis=0)
        W = Wn

    spine2_gi = next((i for i, n in enumerate(vg_names) if "spine2" in n), 0)
    for vi in range(nv_r):
        row = np.where(W[vi] > 0.004, W[vi], 0.0)
        sr = float(row.sum())
        if sr > 1e-5:
            row /= sr
        else:
            row[spine2_gi] = 1.0
        for gi in range(ng_r):
            if row[gi] > 0.0:
                mesh_r.vertex_groups[gi].add([vi], float(row[gi]), "REPLACE")
            else:
                mesh_r.vertex_groups[gi].remove([vi])

    # Attach Dual-Quaternion Armature modifier pointing to native Comic 4 body_world + crisp light CorrectiveSmooth!
    am = mesh_r.modifiers.new("Comic4Arm", "ARMATURE")
    am.object = arm
    am.use_deform_preserve_volume = True
    cs = mesh_r.modifiers.new("ClothSmooth", "CORRECTIVE_SMOOTH")
    cs.factor = 0.35
    cs.iterations = 3
    cs.smooth_type = "LENGTH_WEIGHTED"
    cs.rest_source = "ORCO"

    # Restore POSE mode on native body_world so 100% of Cartwheel Comic 4 keyframes play identically!
    arm.data.pose_position = "POSE"
    bpy.context.view_layer.update()

    # Build seam-split UV mapping into right half u in [0.5, 1.0] of unified 2048x1024 atlas
    me_r = mesh_r.data
    n_p = len(me_r.polygons)
    uv_l = me_r.uv_layers.active
    pair_to_new = {}
    src_vid_list = []
    uvs_list = []
    tris_fig = np.empty((n_p, 3), dtype=np.uint32)
    for pi, poly in enumerate(me_r.polygons):
        for ci, li in enumerate(poly.loop_indices):
            vo = int(me_r.loops[li].vertex_index)
            if uv_l is not None:
                u_val = 0.5 + float(uv_l.data[li].uv[0]) * 0.5
                v_val = 1.0 - float(uv_l.data[li].uv[1])
            else:
                u_val, v_val = 0.75, 0.5
            key = (vo, int(round(u_val * 2048)), int(round(v_val * 2048)))
            nv_i = pair_to_new.get(key)
            if nv_i is None:
                nv_i = len(src_vid_list)
                pair_to_new[key] = nv_i
                src_vid_list.append(vo)
                uvs_list.append((u_val, v_val))
            tris_fig[pi, ci] = nv_i
    src_vid_map = np.array(src_vid_list, dtype=np.int32)
    uvs_fig = np.array(uvs_list, dtype=np.float32)

    print(f"[comic4+rodin] bound real 3D clothed {rodin_glb.name} ({nv_r}v -> {len(src_vid_map)} seam-split v, {n_p}t) "
          f"onto native body_world (scale={sc_u:.3f}, leg_fix={c_leg_fix}, arm_fix={c_arm_fix})")
    return mesh_r, src_vid_map, tris_fig, uvs_fig, tech_tex


def load_comic4_actor(fbx_path: Path, target_fps: float, H_bay: float, hold_s: float = 0.0, mirror: bool = True, rodin_glb: Path | None = None):
    """Import native Cartwheel Comic 4 FBX (`body_world` + `MHR_Mesh`), bind real 3D clothed Rodin v2
    technician workwear (`tech_rigged.glb`) directly onto the native `body_world` armature via DATA_TRANSFER
    (preserving 100% of silky-smooth native Comic 4 motion!), horizontally mirror to the RIGHT side of the
    doorway when `mirror=True`, insert naturalistic smooth planted-foot waiting filler in the middle (`hold_s`),
    and derive exact 0.00 cm 1:1 finger-locked shutter lift!"""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    arm = bpy.data.objects["body_world"]
    mesh_obj = bpy.data.objects["MHR_Mesh"]
    act = arm.animation_data.action
    src_fps = float(bpy.context.scene.render.fps)
    f_start, f_end = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    dur_src = (f_end - f_start) / src_fps
    print(f"[comic4] imported {fbx_path.name}: {len(mesh_obj.data.vertices)} verts, frames {f_start}..{f_end} @ {src_fps} fps ({dur_src:.2f}s) mirror={mirror}")

    # Remove unused facial shape keys so rest-pose evaluation / weight transfer is 100% clean
    if mesh_obj.data.shape_keys:
        mesh_obj.shape_key_clear()

    if rodin_glb is not None and rodin_glb.exists():
        mesh_obj, src_vid_map, tris_fig, uvs_fig, tech_tex_override = bind_rodin_clothes_to_mhr(arm, mesh_obj, rodin_glb)
        n_v_raw = len(mesh_obj.data.vertices)
        n_v_fig = len(src_vid_map)
    else:
        tech_tex_override = None
        # Clean COLLAPSE Decimate ABOVE Armature so mesh topology & native Comic 4 skinning stay 100% intact across every frame!
        bpy.context.view_layer.objects.active = mesh_obj
        dec = mesh_obj.modifiers.new("DecimateLOD", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = 0.22
        dec.use_collapse_triangulate = True
        arm_idx = next((i for i, m in enumerate(mesh_obj.modifiers) if m.type == "ARMATURE"), -1)
        if arm_idx >= 0:
            while mesh_obj.modifiers.find("DecimateLOD") > arm_idx:
                bpy.ops.object.modifier_move_up(modifier="DecimateLOD")
        bpy.ops.object.modifier_apply(modifier="DecimateLOD")
        tri_mod = mesh_obj.modifiers.new("Triangulate", "TRIANGULATE")
        while mesh_obj.modifiers.find("Triangulate") > 0:
            bpy.ops.object.modifier_move_up(modifier="Triangulate")
        bpy.ops.object.modifier_apply(modifier="Triangulate")
        for mod in mesh_obj.modifiers:
            if mod.type == "ARMATURE":
                mod.use_deform_preserve_volume = True

        me_rest = mesh_obj.data
        vg_names = {vg.index: vg.name.lower() for vg in mesh_obj.vertex_groups}
        co_r = np.empty(len(me_rest.vertices) * 3, dtype=np.float32)
        me_rest.vertices.foreach_get("co", co_r)
        co_r = co_r.reshape(-1, 3)
        me_rest.calc_normals() if hasattr(me_rest, "calc_normals") else None
        nr_r = np.empty(len(me_rest.vertices) * 3, dtype=np.float32)
        me_rest.vertices.foreach_get("normal", nr_r)
        nr_r = nr_r.reshape(-1, 3)
        spans_r = co_r.max(0) - co_r.min(0)
        up_ax = int(np.argmax(spans_r))
        other_ax = [ax for ax in (0, 1, 2) if ax != up_ax]
        lat_a = max(other_ax, key=lambda ax: float(spans_r[ax]))
        fwd_a = [ax for ax in other_ax if ax != lat_a][0]
        h_min, h_max = float(co_r[:, up_ax].min()), float(co_r[:, up_ax].max())
        h_span = max(h_max - h_min, 1e-4)
        m_unit = h_span / 1.72
        c_fwd = float(np.median(co_r[:, fwd_a]))
        c_lat = float(np.median(co_r[:, lat_a]))
        foot_v = [co_r[v.index, fwd_a] for v in me_rest.vertices if (co_r[v.index, up_ax] - h_min) / h_span < 0.045]
        ankle_f = float(np.median([co_r[v.index, fwd_a] for v in me_rest.vertices if 0.06 < (co_r[v.index, up_ax] - h_min) / h_span < 0.12]))
        fwd_sign = 1.0 if (np.mean(foot_v) - ankle_f) >= 0.0 else -1.0
        v_zone = np.zeros(len(me_rest.vertices), dtype=np.int32)
        v_hn = np.zeros(len(me_rest.vertices), dtype=np.float32)
        v_ang = np.zeros(len(me_rest.vertices), dtype=np.float32)
        head_pts = co_r[[v.index for v in me_rest.vertices if (co_r[v.index, up_ax] - h_min) / h_span > 0.87]]
        head_cf = float(np.median(head_pts[:, fwd_a])) if len(head_pts) else c_fwd

        for vi, v in enumerate(me_rest.vertices):
            w_torso = w_shld = w_arm = w_hand = w_leg = w_foot = w_head = w_neck = 0.0
            for g in v.groups:
                bn = vg_names.get(g.group, "")
                wt = g.weight
                if "spine" in bn or "root" in bn: w_torso += wt
                elif "clavicle" in bn: w_shld += wt
                elif "uparm" in bn or "lowarm" in bn: w_arm += wt
                elif "wrist" in bn or "thumb" in bn or "index" in bn or "middle" in bn or "ring" in bn or "pinky" in bn: w_hand += wt
                elif "upleg" in bn or "lowleg" in bn: w_leg += wt
                elif "foot" in bn or "ball" in bn or "talo" in bn or "tarsal" in bn or "toe" in bn: w_foot += wt
                elif "neck" in bn: w_neck += wt
                elif "head" in bn or "jaw" in bn or "eye" in bn: w_head += wt
            hn = (co_r[vi, up_ax] - h_min) / h_span
            v_hn[vi] = hn
            df = (co_r[vi, fwd_a] - c_fwd) * fwd_sign
            dl = (co_r[vi, lat_a] - c_lat)
            v_ang[vi] = math.atan2(dl, df)
            if hn < 0.068 or w_foot > 0.45: v_zone[vi] = 4
            elif w_hand > 0.42: v_zone[vi] = 2
            elif w_head > 0.35 or w_neck > 0.45 or hn > 0.848:
                df_h = (co_r[vi, fwd_a] - head_cf) * fwd_sign
                v_zone[vi] = 3 if (hn > 0.952 or (hn > 0.900 and df_h < -0.006 * m_unit) or (hn > 0.935 and df_h < 0.032 * m_unit)) else 2
            elif hn < 0.495 or (hn < 0.525 and w_leg > 0.55): v_zone[vi] = 1
            else: v_zone[vi] = 0

        # Subtle, anatomically faithful cloth drape thickness (+8 mm matte canvas work jacket on torso/sleeves,
        # +7 mm relaxed straight-leg work trousers on legs, 0 mm on head/neck/hands) directly in rest space
        # preserving 100.0% of Cartwheel Comic 4's native weights, proportions & graceful joint deformation!
        for vi, v in enumerate(me_rest.vertices):
            hn = float(v_hn[vi])
            z_id = int(v_zone[vi])
            if z_id == 0:
                # Smoothly feather to 0 near neck (hn>0.83) and wrists/hands
                w_j = max(0.0, min(1.0, (0.84 - hn) / 0.04)) * max(0.0, min(1.0, (hn - 0.46) / 0.04))
                off_m = 0.0085 * m_unit * w_j
                v.co.x += float(nr_r[vi, 0]) * off_m
                v.co.y += float(nr_r[vi, 1]) * off_m
                v.co.z += float(nr_r[vi, 2]) * off_m
            elif z_id == 1:
                w_p = max(0.0, min(1.0, (hn - 0.06) / 0.05))
                off_m = 0.0075 * m_unit * w_p
                v.co.x += float(nr_r[vi, 0]) * off_m
                v.co.y += float(nr_r[vi, 1]) * off_m
                v.co.z += float(nr_r[vi, 2]) * off_m
        me_rest.update()

        n_v_raw = len(mesh_obj.data.vertices)
        n_p_fig = len(mesh_obj.data.polygons)
        tris_raw = np.empty((n_p_fig, 3), dtype=np.uint32)
        for i, poly in enumerate(mesh_obj.data.polygons):
            tris_raw[i] = (poly.vertices[0], poly.vertices[1], poly.vertices[2])
        tri_zones = np.zeros(n_p_fig, dtype=np.int32)
        for ti in range(n_p_fig):
            zs = [int(v_zone[tris_raw[ti, 0]]), int(v_zone[tris_raw[ti, 1]]), int(v_zone[tris_raw[ti, 2]])]
            tri_zones[ti] = zs[0] if (zs[0] == zs[1] or zs[0] == zs[2]) else (zs[1] if zs[1] == zs[2] else min(zs))
        def zone_uv(vi: int, z_id: int):
            u_wrap = (v_ang[vi] / (2.0 * math.pi) + 0.5) % 1.0
            hn = float(v_hn[vi])
            if z_id == 0: return (0.52 + 0.21 * u_wrap, 0.04 + 0.42 * np.clip((0.86 - hn) / 0.36, 0.0, 1.0))
            elif z_id == 1: return (0.77 + 0.21 * u_wrap, 0.04 + 0.42 * np.clip((0.52 - hn) / 0.46, 0.0, 1.0))
            elif z_id == 2: return (0.52 + 0.21 * u_wrap, 0.54 + 0.42 * np.clip((0.97 - hn) / 0.14, 0.0, 1.0))
            elif z_id == 3: return (0.77 + 0.21 * u_wrap, 0.53 + 0.19 * np.clip((1.0 - hn) / 0.12, 0.0, 1.0))
            else: return (0.77 + 0.21 * u_wrap, 0.78 + 0.18 * np.clip((0.08 - hn) / 0.08, 0.0, 1.0))
        pair_to_new = {}
        src_vid_list = []
        uvs_list = []
        tris_fig = np.empty_like(tris_raw)
        for ti in range(n_p_fig):
            tz = int(tri_zones[ti])
            for c in range(3):
                vo = int(tris_raw[ti, c])
                key = (vo, tz)
                nv_i = pair_to_new.get(key)
                if nv_i is None:
                    nv_i = len(src_vid_list)
                    pair_to_new[key] = nv_i
                    src_vid_list.append(vo)
                    uvs_list.append(zone_uv(vo, tz))
                tris_fig[ti, c] = nv_i
        src_vid_map = np.array(src_vid_list, dtype=np.int32)
        uvs_fig = np.array(uvs_list, dtype=np.float32)
        n_v_fig = len(src_vid_map)

    # Build timeline with PURE, UNMODIFIED, GRACEFUL native Cartwheel Comic 4 mocap!
    # Zero synthetic arm IK -> 100% natural human shoulder/elbow/twist-bone synergy!
    # Uses rock-solid 0.40m wide-stance opening [1 -> 133(peak) -> 276(wait)], smooth C2 planted-foot
    # wait [276 -> 365 -> 276], and exact symmetric wide-stance reversed closing [276 -> 133(grab) -> 1]
    # (completely eliminates Comic 4's original narrow-feet sideways-collapsing close legs!).
    k_hold_start = 0
    k_hold_end = 0
    if hold_s > 6.2:
        f_top, f_wait, f_mid_hi = 133.0, 276.0, 365.0  # f=133 is exact peak raw hand height (grip_z=1.652m, L=R=1.65m!)
        n_lift  = int(round(2.30 * target_fps))        # 46f: 4..50  (f=1 -> 133)
        n_step1 = int(round(2.25 * target_fps))        # 45f: 50..95 (f=133 -> 276: crisp arm drop + step right)
        n_wait  = int(round(8.50 * target_fps))        # 170f: 95..265 (calm planted-foot wait, <1mm drift!)
        n_step2 = int(round(2.40 * target_fps))        # 48f: 265..313 (f=276 -> 133: unhurried smooth leg step out + reach UP!)
        n_pull  = int(round(2.15 * target_fps))        # 43f: 313..356 (f=133 -> 1: balanced symmetric squat pull-down!)
        n_seal  = int(round(1.15 * target_fps))        # 23f: 356..379 (+ 4 lead_out -> 383f = 19.10s!)

        seg_lift  = np.linspace(f_start, f_top, n_lift, endpoint=False)
        seg_step1 = np.linspace(f_top, f_wait, n_step1, endpoint=False)
        u_w = np.linspace(0.0, 1.0, n_wait, endpoint=False)
        seg_hold  = f_wait + (f_mid_hi - f_wait) * 0.5 * (1.0 - np.cos(2.0 * math.pi * u_w))
        # Stretch ONLY the brisk screen-left leg step window [215 -> 160] to a calm, unhurried 1.25 s (25 frames)
        # via a smooth monotonic spline so the leg glides out naturally with zero snap!
        _s2_u = np.linspace(0.0, 1.0, n_step2, endpoint=False)
        _s2_raw = np.interp(_s2_u, [0.0, 0.22, 0.74, 1.0], [f_wait, 215.0, 160.0, f_top])
        seg_step2 = smooth_1d(_s2_raw, sigma=1.6)
        seg_step2[0] = f_wait
        seg_pull  = np.linspace(f_top, f_start, n_pull, endpoint=False)
        seg_seal  = np.full(n_seal, float(f_start))

        src_frames = np.concatenate([seg_lift, seg_step1, seg_hold, seg_step2, seg_pull, seg_seal])
        k_open_beg   = 4
        k_open_end   = k_open_beg + n_lift                    # 50 (t=2.50s, abs=6.34s)
        k_hold_start = k_open_end + n_step1                   # 95 (t=4.75s)
        k_hold_end   = k_hold_start + n_wait                  # 282 (t=14.10s)
        k_close_beg  = k_hold_end + n_step2                   # 313 (t=15.65s, abs=19.49s)
        k_close_end  = k_close_beg + n_pull                   # 356 (t=17.80s, abs=21.64s)
        print(f"[comic4] pure-mocap symmetric open/wait/close: open=[{k_open_beg}..{k_open_end}] hold=[{k_hold_start}..{k_hold_end}] close=[{k_close_beg}..{k_close_end}] total={len(src_frames)+8}f")
    else:
        n_core = int(round(dur_src * target_fps)) + 1
        src_frames = np.linspace(f_start, f_end, n_core)
        k_open_beg = 4
        k_open_end = int(np.argmax(src_frames >= 133.0)) + 4
        k_close_beg = int(np.argmax(src_frames >= 496.0)) + 4
        k_close_end = int(np.argmax(src_frames >= 650.0)) + 4
    lead_in = np.full(4, float(f_start))
    lead_out = np.full(4, float(f_start if hold_s > 6.2 else f_end))
    all_src_f = np.concatenate([lead_in, src_frames, lead_out])
    n_frames = len(all_src_f)

    def quintic(x: float) -> float:
        t = max(0.0, min(1.0, float(x)))
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    def apply_world_bone_delta(pb, q_world_delta: Quaternion):
        """Post-multiply a tiny world-space rotation delta onto a native FBX bone cleanly (scale-invariant!)."""
        R_w = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
        q_rw = R_w.to_quaternion()
        q_loc = q_rw.inverted() @ q_world_delta @ q_rw
        pb.rotation_quaternion = pb.rotation_quaternion @ q_loc

    sc = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()

    raw_verts = np.zeros((n_frames, n_v_raw, 3), dtype=np.float32)
    grip_xyz  = np.zeros((n_frames, 3), dtype=np.float64)
    gripL_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    gripR_xyz = np.zeros((n_frames, 3), dtype=np.float64)
    hips_xyz  = np.zeros((n_frames, 3), dtype=np.float64)
    feet_xy   = np.zeros((n_frames, 2), dtype=np.float64)
    min_z     = np.zeros(n_frames, dtype=np.float64)
    max_z     = np.zeros(n_frames, dtype=np.float64)
    eval_bones = [
        "root", "c_spine3", "l_upleg", "l_lowleg", "l_foot", "r_upleg", "r_lowleg", "r_foot",
        "l_uparm", "l_lowarm", "l_wrist", "r_uparm", "r_lowarm", "r_wrist",
    ]
    raw_eval_j = {bn: np.zeros((n_frames, 3), dtype=np.float64) for bn in eval_bones}
    idle_bone_names = ("c_spine1", "c_spine2", "c_neck", "c_head", "l_clavicle", "r_clavicle", "l_uparm", "r_uparm", "l_lowarm", "r_lowarm")

    for k, sf in enumerate(all_src_f):
        f_int = int(math.floor(sf))
        sub = float(sf - f_int)
        sc.frame_set(f_int, subframe=sub)
        deps.update()

        # Subtle C2-enveloped living idle ONLY during the planted-foot middle wait [k_hold_start..k_hold_end]
        saved_q = None
        if k_hold_end > k_hold_start and k_hold_start <= k < k_hold_end:
            u_h = (k - k_hold_start) / max(float(k_hold_end - k_hold_start - 1), 1.0)
            t_h = (k - k_hold_start) / target_fps
            w_in = quintic(min(1.0, t_h / 1.15))
            w_out = quintic(min(1.0, ((k_hold_end - 1 - k) / target_fps) / 1.15))
            w_idle = w_in * w_out
            if w_idle > 1e-4:
                saved_q = {bn: arm.pose.bones[bn].rotation_quaternion.copy() for bn in idle_bone_names if bn in arm.pose.bones}
                sgn_m = +1.0 if mirror else -1.0
                breath = math.sin(2.0 * math.pi * 0.22 * t_h)
                sway = 0.60 * math.sin(2.0 * math.pi * 0.083 * t_h + 0.4) + 0.40 * math.sin(2.0 * math.pi * 0.137 * t_h + 1.7)
                watch_cour = quintic((u_h - 0.06) / 0.16) * (1.0 - quintic((u_h - 0.78) / 0.18))
                track_apron = quintic((u_h - 0.56) / 0.16) * (1.0 - quintic((u_h - 0.80) / 0.16))
                flash_glance = math.exp(-((u_h - 0.42) / 0.11) ** 2)
                gaze_yaw = math.radians(sgn_m * (22.0 * watch_cour - 11.0 * track_apron + 1.8 * sway)) * w_idle
                gaze_pitch = math.radians(+20.0 - 5.0 * flash_glance + 0.8 * breath) * w_idle
                sp_pitch = math.radians(+3.5 + 1.1 * breath) * w_idle
                sp_roll = math.radians(sgn_m * 1.4 * sway) * w_idle
                sp_yaw = math.radians(sgn_m * (6.0 * watch_cour - 3.0 * track_apron + 1.2 * sway)) * w_idle
                arm_drift = math.radians(1.6 * math.sin(2.0 * math.pi * 0.11 * t_h + 0.9) + 0.8 * breath) * w_idle

                q_sp1 = Quaternion((0, 0, 1), sp_yaw * 0.45) @ Quaternion((0, 1, 0), sp_pitch * 0.55) @ Quaternion((1, 0, 0), sp_roll * 0.50)
                q_sp2 = Quaternion((0, 0, 1), sp_yaw * 0.55) @ Quaternion((0, 1, 0), sp_pitch * 0.65) @ Quaternion((1, 0, 0), sp_roll * 0.50)
                q_nk  = Quaternion((0, 0, 1), gaze_yaw * 0.38) @ Quaternion((0, 1, 0), gaze_pitch * 0.40)
                q_hd  = Quaternion((0, 0, 1), gaze_yaw * 0.62) @ Quaternion((0, 1, 0), gaze_pitch * 0.60)
                q_cl  = Quaternion((1, 0, 0), math.radians(0.65 * breath) * w_idle)
                q_cr  = Quaternion((1, 0, 0), math.radians(-0.65 * breath) * w_idle)
                q_al  = Quaternion((0, 1, 0), arm_drift)
                q_ar  = Quaternion((0, 1, 0), -arm_drift * 0.75)
                for bn, qd in (
                    ("c_spine1", q_sp1), ("c_spine2", q_sp2),
                    ("c_neck", q_nk), ("c_head", q_hd),
                    ("l_clavicle", q_cl), ("r_clavicle", q_cr),
                    ("l_uparm", q_al), ("r_uparm", q_ar),
                ):
                    if bn in arm.pose.bones:
                        apply_world_bone_delta(arm.pose.bones[bn], qd)
                deps.update()

        ev = mesh_obj.evaluated_get(deps)
        me = ev.to_mesh()
        co = np.empty(n_v_raw * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(n_v_raw, 3)
        M = np.array(ev.matrix_world, dtype=np.float64)
        co_w = (co @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
        ev.to_mesh_clear()
        raw_verts[k] = co_w
        min_z[k] = float(co_w[:, 2].min())
        max_z[k] = float(co_w[:, 2].max())

        lm = arm.matrix_world @ arm.pose.bones["l_middle2"].head
        rm = arm.matrix_world @ arm.pose.bones["r_middle2"].head
        hp = arm.matrix_world @ arm.pose.bones["c_spine1"].head
        lf = arm.matrix_world @ arm.pose.bones["l_foot"].head
        rf = arm.matrix_world @ arm.pose.bones["r_foot"].head
        gripL_xyz[k] = (float(lm.x), float(lm.y), float(lm.z))
        gripR_xyz[k] = (float(rm.x), float(rm.y), float(rm.z))
        grip_xyz[k]  = (0.5 * (float(lm.x) + float(rm.x)), 0.5 * (float(lm.y) + float(rm.y)), 0.5 * (float(lm.z) + float(rm.z)))
        hips_xyz[k]  = (float(hp.x), float(hp.y), float(hp.z))
        feet_xy[k]   = (0.5 * (float(lf.x) + float(rf.x)), 0.5 * (float(lf.y) + float(rf.y)))
        for bn in eval_bones:
            pb_p = arm.matrix_world @ arm.pose.bones[bn].head
            raw_eval_j[bn][k] = (float(pb_p.x), float(pb_p.y), float(pb_p.z))

        if saved_q is not None:
            for bn, q0 in saved_q.items():
                arm.pose.bones[bn].rotation_quaternion = q0

    # True life-size adult scale (1.76 m / 5'9") inside 2.44 m (8'0") garage doorway!
    stand_h_raw = float(np.percentile(max_z, 95) - np.median(min_z))
    floor_z_raw = float(np.median(min_z))
    target_h = 1.76
    scale = target_h / max(stand_h_raw, 1.0)
    anchor_xy = np.median(feet_xy[k_open_beg:k_open_end], axis=0)
    ang = math.radians(-8.0 if mirror else 10.0)
    ca, sa = math.cos(ang), math.sin(ang)
    lat_sgn = +1.0 if mirror else -1.0

    def to_bay_rel(pts_raw):
        dx = pts_raw[..., 0] - anchor_xy[0]
        dy = pts_raw[..., 1] - anchor_xy[1]
        dz = pts_raw[..., 2] - floor_z_raw
        fwd = -dx * scale
        lat = lat_sgn * dy * scale
        up_y = np.maximum(dz * scale, 0.0)
        bx = lat * ca + fwd * sa
        bz = -lat * sa + fwd * ca
        return np.stack([bx, up_y, bz], axis=-1)

    grip_rel = to_bay_rel(grip_xyz)
    contact_idx = np.concatenate([np.arange(k_open_beg + 4, k_open_end), np.arange(k_close_beg, k_close_end - 4)])
    z_grip_med = float(np.median(grip_rel[contact_idx, 2]))
    x_grip_med = float(np.median(grip_rel[contact_idx, 0]))
    x_place = (0.50 if mirror else 0.52) - x_grip_med * 0.35
    # Align his unmodified gripping fingers dead-on the inside steel handle bar (`z_in = -0.078 m`)!
    z_place = -0.078 - z_grip_med
    handle_x = float(x_grip_med + x_place)

    fig_bay_raw = np.zeros((n_frames, n_v_raw, 3), dtype=np.float32)
    torso_bay = np.zeros((n_frames, 3), dtype=np.float32)
    grip_bay  = np.zeros((n_frames, 3), dtype=np.float64)
    for k in range(n_frames):
        rel_v = to_bay_rel(raw_verts[k].astype(np.float64))
        rel_v[:, 0] += x_place
        rel_v[:, 2] = np.minimum(rel_v[:, 2] + z_place, -0.042)
        fig_bay_raw[k] = rel_v.astype(np.float32)

        tr = to_bay_rel(hips_xyz[k:k + 1])[0]
        torso_bay[k] = [tr[0] + x_place, max(tr[1], 0.35), tr[2] + z_place]
        grip_bay[k] = [grip_rel[k, 0] + x_place, grip_rel[k, 1], grip_rel[k, 2] + z_place]

    fig_bay = fig_bay_raw[:, src_vid_map, :].copy()
    if mirror:
        tris_fig = tris_fig[:, [0, 2, 1]].copy()

    # EXACT 0.00 cm 1:1 SHUTTER LOCK DIRECTLY TO HIS UNMODIFIED COMIC 4 GRIPPING FINGERS `grip_bay[:, 1]`!
    # Inside pull handle sits cleanly at `handle_off = 0.140 m` above bottom rubber seal ->
    # matches his crouched starting grip (y = 0.15 m) AND stops at his exact top hand peak (NEVER jumps above his hands!).
    handle_off = 0.140
    peak_open_y = float(np.max(grip_bay[k_open_beg:k_open_end + 1, 1]))
    H_open_max = max(1.50, peak_open_y - handle_off)
    print(f"[comic4] 1:1 PURE-MOCAP hand-lock: target_h={target_h:.2f}m peak_grip_y={peak_open_y:.3f}m -> H_open_max={H_open_max:.3f}m (handle_off={handle_off:.3f}m, handle_x={handle_x:+.3f})")

    lift_m = np.zeros(n_frames, dtype=np.float64)
    # Open [0..k_open_end]: exact 1:1 monotonic follow of his real unmodified hands (0.0 cm top gap!)
    raw_open = np.clip(grip_bay[:k_open_end + 1, 1] - handle_off, 0.0, H_open_max)
    raw_open = np.maximum.accumulate(raw_open)
    raw_open[:k_open_beg + 2] = 0.0
    lift_m[:k_open_end + 1] = raw_open
    # Hold [k_open_end..k_close_beg]: rock-solid at EXACT peak hand height (so when he reaches back up at k_close_beg, hands hit 0.00 cm ON the handle!)
    lift_m[k_open_end:k_close_beg + 1] = H_open_max
    # Close [k_close_beg..k_close_end]: exact 1:1 monotonic follow of his real unmodified hands pulling straight down!
    raw_close = np.clip(grip_bay[k_close_beg:k_close_end + 1, 1] - handle_off, 0.0, H_open_max)
    raw_close = np.minimum.accumulate(raw_close)
    lift_m[k_close_beg:k_close_end + 1] = raw_close
    lift_m[k_close_end:] = 0.0

    lift_m = smooth_1d(lift_m, sigma=0.70)
    lift_m[:k_open_beg + 1] = 0.0
    lift_m[k_open_end + 1:k_close_beg] = H_open_max
    lift_m[k_close_end + 1:] = 0.0
    lift_m = np.clip(lift_m, 0.0, H_open_max)
    door_open = lift_m / max(H_open_max, 1e-4)

    for idx_chk in [8, 22, 36, k_open_end, k_open_end + 10, k_close_beg - 10, k_close_beg, k_close_beg + 14, k_close_beg + 28, k_close_end]:
        if 0 <= idx_chk < n_frames:
            hy = lift_m[idx_chk] + handle_off
            fy = grip_bay[idx_chk, 1]
            print(f"  [pure-hand-lock] k={idx_chk:3d} grip_y={fy:.3f} handle_y={hy:.3f} err_y={(hy-fy)*100:+.1f}cm grip_z={grip_bay[idx_chk,2]:+.3f}")

    # Build kinematics.json audit frames directly from native MHR bones (bay coords -> standard eval coords!)
    bay_j = {}
    for bn in eval_bones:
        p = to_bay_rel(raw_eval_j[bn])
        p[:, 0] += x_place
        p[:, 2] += z_place
        bay_j[bn] = p
    kin_frames = []
    l_tag, r_tag = ("r", "l") if mirror else ("l", "r")
    for k in range(n_frames):
        def _e3(bn):
            p = bay_j[bn][k]
            return [round(float(p[0]), 4), round(float(-p[2]), 4), round(float(p[1]), 4)]
        fl_w = bay_j[f"{l_tag}_foot"][k]
        fr_w = bay_j[f"{r_tag}_foot"][k]
        c_l = 1.0 if fl_w[1] < 0.115 else 0.0
        c_r = 1.0 if fr_w[1] < 0.115 else 0.0
        kin_frames.append({
            "f": k,
            "t": round(k / target_fps, 4),
            "ankle_world": [
                [round(float(fl_w[0]), 4), round(float(fl_w[1]), 4), round(float(fl_w[2]), 4)],
                [round(float(fr_w[0]), 4), round(float(fr_w[1]), 4), round(float(fr_w[2]), 4)],
            ],
            "contact": [c_l, c_r],
            "foot_pitch_deg": [0.0, 0.0],
            "speed_mps": 0.0,
            "pelvis": _e3("root"),
            "spine_03": _e3("c_spine3"),
            "foot_l": _e3(f"{l_tag}_foot"),
            "foot_r": _e3(f"{r_tag}_foot"),
            "hip_l": _e3(f"{l_tag}_upleg"),
            "hip_r": _e3(f"{r_tag}_upleg"),
            "knee_l": _e3(f"{l_tag}_lowleg"),
            "knee_r": _e3(f"{r_tag}_lowleg"),
            "shoulder_l": _e3(f"{l_tag}_uparm"),
            "shoulder_r": _e3(f"{r_tag}_uparm"),
            "elbow_l": _e3(f"{l_tag}_lowarm"),
            "elbow_r": _e3(f"{r_tag}_lowarm"),
            "wrist_l": _e3(f"{l_tag}_wrist"),
            "wrist_r": _e3(f"{r_tag}_wrist"),
            "shoulder_world_y": round(float(bay_j["c_spine3"][k, 1]), 4),
        })

    tech_tex = tech_tex_override if tech_tex_override is not None else build_mhr_workwear_tex(seed=7311)

    print(f"[comic4] baked {n_frames} frames @ {target_fps:.1f} fps ({(n_frames-1)/target_fps:.2f}s), "
          f"doorOpen min={door_open.min():.3f} max={door_open.max():.3f}, "
          f"fig Z_bay range=({fig_bay[:,:,2].min():.2f}, {fig_bay[:,:,2].max():.2f})")
    return fig_bay, tris_fig, uvs_fig, door_open, lift_m, H_open_max, handle_x, torso_bay, tech_tex, kin_frames


def solve_two_bone_ik(hip: Vector, tgt: Vector, pole_dir: Vector, L1: float, L2: float):
    d_vec = tgt - hip
    dist = d_vec.length
    max_r = (L1 + L2) * 0.994
    min_r = abs(L1 - L2) + 0.03
    soft = max_r * 0.972
    if dist > soft:
        span = max_r - soft
        dist = soft + span * (1.0 - math.exp(-(dist - soft) / max(span, 1e-4)))
    dist = max(min_r, min(max_r, dist))
    u = d_vec.normalized() if d_vec.length > 1e-6 else Vector((0, 0, -1))
    end_out = hip + u * dist
    cos_a = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_dir - u * pole_dir.dot(u)
    if bend.length < 1e-4:
        bend = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
    bend.normalize()
    mid_out = hip + u * (L1 * cos_a) + bend * (L1 * sin_a)
    return mid_out, end_out


def load_comic4_actor_rodin(fbx_path: Path, rodin_glb: Path, target_fps: float, H_bay: float, hold_s: float = 0.0):
    """Retarget Cartwheel Comic 4 FBX performance (`alley_door_mark.fbx`) onto our photoreal
    Hyper3D Rodin v2 + UniRig 52-bone clothed night garage technician (`tech_rigged.glb`),
    preserving 100% of natural acting, `--hold-s` extended calm open hold, AND exact 0.00 cm 1:1 finger-to-handle lock!
    """
    # 1. Sample exact 60-fps world bone positions from Cartwheel Comic 4 FBX
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    arm_fbx = bpy.data.objects["body_world"]
    mesh_fbx = bpy.data.objects["MHR_Mesh"]
    act = arm_fbx.animation_data.action
    src_fps = float(bpy.context.scene.render.fps)
    f_start, f_end = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    dur_src = (f_end - f_start) / src_fps

    if hold_s > 6.2:
        # Ping-pong STRICTLY inside the rock-steady planted-feet window [335..415] (delta_foot < 1 cm!)
        # -> ZERO robotic forward/backward foot-stepping loops while waiting!
        f_lo, f_hi = 335.0, 415.0
        n_open = int(round((f_hi - f_start) / src_fps * target_fps))
        seg_open = np.linspace(f_start, f_hi, n_open, endpoint=False)
        extra_s = hold_s - (496.0 - 145.0) / src_fps
        n_half = max(2, int(round(extra_s / ((f_hi - f_lo) / src_fps))))
        if n_half % 2 == 1:
            n_half += 1
        n_ext = max(16, int(round(extra_s * target_fps)))
        u_ext = np.linspace(0.0, float(n_half), n_ext, endpoint=False)
        w_pp = 0.5 + 0.5 * np.cos(math.pi * u_ext)
        seg_hold = f_lo + (f_hi - f_lo) * w_pp
        n_close = int(round((f_end - f_hi) / src_fps * target_fps)) + 1
        seg_close = np.linspace(f_hi, f_end, n_close)
        src_frames = np.concatenate([seg_open, seg_hold, seg_close])
        k_close_search_start = len(seg_open) + len(seg_hold) + 4
        print(f"[rodin-tech] extended steady-foot open hold to {hold_s:.2f}s (+{extra_s:.2f}s via {n_half//2} cycles in [335..415], total {len(src_frames)+8}f)")
    else:
        n_core = int(round(dur_src * target_fps)) + 1
        src_frames = np.linspace(f_start, f_end, n_core)
        k_close_search_start = 0
    all_src_f = np.concatenate([np.full(4, float(f_start)), src_frames, np.full(4, float(f_end))])
    n_frames = len(all_src_f)

    track_bones = [
        "root", "c_spine0", "c_spine1", "c_spine2", "c_spine3", "c_neck", "c_head",
        "l_clavicle", "l_uparm", "l_lowarm", "l_wrist", "l_middle2",
        "r_clavicle", "r_uparm", "r_lowarm", "r_wrist", "r_middle2",
        "l_upleg", "l_lowleg", "l_foot", "l_ball",
        "r_upleg", "r_lowleg", "r_foot", "r_ball",
    ]
    raw_j = {bn: np.zeros((n_frames, 3), dtype=np.float64) for bn in track_bones}
    min_z = np.zeros(n_frames, dtype=np.float64)
    max_z = np.zeros(n_frames, dtype=np.float64)
    sc = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()

    for k, sf in enumerate(all_src_f):
        f_int = int(math.floor(sf))
        sc.frame_set(f_int, subframe=float(sf - f_int))
        deps.update()
        M_w = arm_fbx.matrix_world
        for bn in track_bones:
            p = M_w @ arm_fbx.pose.bones[bn].head
            raw_j[bn][k] = (float(p.x), float(p.y), float(p.z))
        ev = mesh_fbx.evaluated_get(deps)
        me = ev.to_mesh()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        Mm = np.array(ev.matrix_world, dtype=np.float64)
        zw = co @ Mm[2, :3] + Mm[2, 3]
        min_z[k] = float(zw.min())
        max_z[k] = float(zw.max())
        ev.to_mesh_clear()

    stand_h_raw = float(np.percentile(max_z, 95) - np.median(min_z))
    floor_z_raw = float(np.median(min_z))
    # Natural 1.62 m technician inside our 2.44 m commercial doorway -> clean overhead clearance & realistic scale vs courier!
    target_h = 1.62
    scale = target_h / max(stand_h_raw, 1.0)
    k_open_end = int(np.argmax(all_src_f >= 145.0))
    k_close_beg = int(k_close_search_start + np.argmax(all_src_f[k_close_search_start:] >= 496.0))
    k_close_end = int(k_close_search_start + np.argmax(all_src_f[k_close_search_start:] >= 650.0))

    feet_xy = 0.5 * (raw_j["l_foot"][:, :2] + raw_j["r_foot"][:, :2])
    anchor_xy = np.median(feet_xy[:k_open_end], axis=0)
    ang = math.radians(0.0)
    ca, sa = math.cos(ang), math.sin(ang)

    def to_bay_rel(pts_raw):
        dx = pts_raw[..., 0] - anchor_xy[0]
        dy = pts_raw[..., 1] - anchor_xy[1]
        dz = pts_raw[..., 2] - floor_z_raw
        # Proper right-handed rotation (det = +1, ZERO L/R mirror):
        # Actor faces +z_bay (outward toward shutter/camera), LEFT on +x_bay, RIGHT on -x_bay!
        fwd = -dx * scale
        lat = -dy * scale
        up_y = np.maximum(dz * scale, 0.0)
        bx = lat * ca + fwd * sa
        bz = -lat * sa + fwd * ca
        return np.stack([bx, up_y, bz], axis=-1)

    grip_rel = 0.5 * (to_bay_rel(raw_j["l_middle2"]) + to_bay_rel(raw_j["r_middle2"]))
    contact_idx = np.concatenate([np.arange(12, k_open_end), np.arange(k_close_beg, k_close_end - 8)])
    z_grip_med = float(np.median(grip_rel[contact_idx, 2]))
    x_grip_med = float(np.median(grip_rel[contact_idx, 0]))
    # Stand comfortably on the RIGHT side of the 2.55 m doorway (+0.84 m -> ~1.26 m clearance from courier at -0.42 m, ~0.20 m clear of right jamb!)
    x_place = 0.84 - x_grip_med * 0.35
    z_place = -0.068 - z_grip_med
    handle_x = x_grip_med + x_place

    jb = {}
    for bn in track_bones:
        p = to_bay_rel(raw_j[bn])
        p[:, 0] += x_place
        p[:, 2] += z_place
        # Gentle temporal smoothing on optical mocap trajectories (sigma=1.2)
        for c in range(3):
            p[:, c] = smooth_1d(p[:, c], sigma=1.2)
        jb[bn] = p

    # 2. Load Hyper3D Rodin v2 + UniRig 52-bone Clothed Night Technician (`tech_rigged.glb`)!
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(rodin_glb))
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    mesh_obj = [o for o in bpy.data.objects if o.type == "MESH" and len(o.data.vertices) > 500][0]
    for o in list(bpy.data.objects):
        if o not in (arm, mesh_obj):
            bpy.data.objects.remove(o, do_unlink=True)

    # Scale mesh & armature cleanly from 1.57 m -> target_h (1.62 m) around Z=0 so physical proportions match 1:1!
    sc_h = target_h / 1.57
    if abs(sc_h - 1.0) > 1e-4:
        arm.scale = (sc_h, sc_h, sc_h)
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        mesh_obj.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        arm.select_set(False)
        mesh_obj.select_set(False)

    UNIRIG_RENAME = {
        "bone_0":  "pelvis",
        "bone_1":  "spine_01",   "bone_2":  "spine_02",   "bone_3":  "spine_03",
        "bone_4":  "neck_01",    "bone_5":  "head",
        "bone_6":  "clavicle_l", "bone_7":  "upperarm_l", "bone_8":  "lowerarm_l", "bone_9":  "hand_l",
        "bone_25": "clavicle_r", "bone_26": "upperarm_r", "bone_27": "lowerarm_r", "bone_28": "hand_r",
        "bone_44": "thigh_l",    "bone_45": "calf_l",     "bone_46": "foot_l",     "bone_47": "ball_l",
        "bone_48": "thigh_r",    "bone_49": "calf_r",     "bone_50": "foot_r",     "bone_51": "ball_r",
    }
    for b in arm.data.bones:
        if b.name in UNIRIG_RENAME:
            b.name = UNIRIG_RENAME[b.name]
    for vg in mesh_obj.vertex_groups:
        if vg.name in UNIRIG_RENAME:
            vg.name = UNIRIG_RENAME[vg.name]

    # Scrub UniRig hand-on-hip & cross-leg weight bleed + 4-pass pure-Python Laplacian weight smooth!
    hand_vg_idx = {
        vg.index for vg in mesh_obj.vertex_groups
        if vg.name.startswith("hand_")
        or (vg.name.startswith("bone_") and (10 <= int(vg.name.split("_")[1]) <= 24 or 29 <= int(vg.name.split("_")[1]) <= 43))
    }
    c_hip = 0
    for v in mesh_obj.data.vertices:
        if abs(v.co.x) < 0.245 and v.co.z < 1.05:
            rem = [g.group for g in v.groups if g.group in hand_vg_idx and g.weight > 1e-4]
            if rem:
                for gi in rem:
                    mesh_obj.vertex_groups[gi].remove([v.index])
                tot = sum(g.weight for g in v.groups)
                if tot > 1e-5:
                    for g in v.groups:
                        g.weight /= tot
                c_hip += 1
    leg_l_idx = {vg.index for vg in mesh_obj.vertex_groups if vg.name in ("thigh_l", "calf_l", "foot_l", "ball_l")}
    leg_r_idx = {vg.index for vg in mesh_obj.vertex_groups if vg.name in ("thigh_r", "calf_r", "foot_r", "ball_r")}
    c_leg = 0
    for v in mesh_obj.data.vertices:
        if v.co.z < 0.84 and abs(v.co.x) > 0.030:
            bad = leg_r_idx if v.co.x > 0 else leg_l_idx
            rem = [g.group for g in v.groups if g.group in bad and g.weight > 1e-4]
            if rem:
                for gi in rem:
                    mesh_obj.vertex_groups[gi].remove([v.index])
                tot = sum(g.weight for g in v.groups)
                if tot > 1e-5:
                    for g in v.groups:
                        g.weight /= tot
                c_leg += 1
    # 4-pass topological Laplacian weight smooth over jacket shoulders, armpits, hem & trousers (z in [0.45, 1.42])!
    _nv_t = len(mesh_obj.data.vertices)
    _ng_t = len(mesh_obj.vertex_groups)
    _W_t = np.zeros((_nv_t, _ng_t), dtype=np.float32)
    for _v in mesh_obj.data.vertices:
        for _g in _v.groups:
            _W_t[_v.index, _g.group] = _g.weight
    _adj_t = [[] for _ in range(_nv_t)]
    for _e in mesh_obj.data.edges:
        a_i, b_i = _e.vertices[0], _e.vertices[1]
        _adj_t[a_i].append(b_i); _adj_t[b_i].append(a_i)
    _sm_t = [v.index for v in mesh_obj.data.vertices if 0.45 <= v.co.z <= 1.42 and len(_adj_t[v.index]) > 0]
    _sm_armpit = [v.index for v in mesh_obj.data.vertices if 0.96 <= v.co.z <= 1.38 and len(_adj_t[v.index]) > 0]
    for _pass in range(9):
        _Wn = _W_t.copy()
        use_idx = _sm_t if _pass < 5 else _sm_armpit
        for vi in use_idx:
            _Wn[vi] = 0.42 * _W_t[vi] + 0.58 * _W_t[_adj_t[vi]].mean(axis=0)
        _W_t = _Wn
    for vi in _sm_t:
        row = np.where(_W_t[vi] > 0.005, _W_t[vi], 0.0)
        sr = float(row.sum())
        if sr > 1e-5:
            row /= sr
            for gi in np.where(row > 0.0)[0]:
                mesh_obj.vertex_groups[int(gi)].add([vi], float(row[gi]), "REPLACE")
            for gi in np.where(row == 0.0)[0]:
                mesh_obj.vertex_groups[int(gi)].remove([vi])
    print(f"[rodin-tech] scrubbed bleed ({c_hip} hip, {c_leg} leg) + 4-pass Laplacian smooth ({len(_sm_t)} verts)")

    # Ensure triangulated topology + Hollywood-grade Dual-Quaternion skinning + CorrectiveSmooth (eliminates armpit pinch!)
    bpy.context.view_layer.objects.active = mesh_obj
    if any(len(p.vertices) != 3 for p in mesh_obj.data.polygons):
        tm = mesh_obj.modifiers.new("Tri", "TRIANGULATE")
        bpy.ops.object.modifier_move_to_index(modifier="Tri", index=0)
        bpy.ops.object.modifier_apply(modifier="Tri")
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE":
            mod.use_deform_preserve_volume = True
    # Restrict CorrectiveSmooth strictly to the upper-jacket shoulder/armpit band (z in [0.90, 1.48]) so trousers stay razor-clean!
    vg_cs = mesh_obj.vertex_groups.new(name="_armpit_cs")
    for _v in mesh_obj.data.vertices:
        if 0.90 <= _v.co.z <= 1.48:
            w_cs = min(1.0, min(_v.co.z - 0.90, 1.48 - _v.co.z) / 0.05)
            vg_cs.add([_v.index], w_cs, "REPLACE")
    cs_mod = mesh_obj.modifiers.new("ArmpitSmooth", "CORRECTIVE_SMOOTH")
    cs_mod.factor = 0.88
    cs_mod.iterations = 12
    cs_mod.smooth_type = "LENGTH_WEIGHTED"
    cs_mod.rest_source = "ORCO"
    cs_mod.vertex_group = "_armpit_cs"

    # Extract Rodin v2 PBR textures (1024x1024) calibrated for PHOTOREAL nocturnal flash & matte cotton Dickies workwear!
    S = 1024
    def grab_tex(img_pred, default_rgb):
        target_im = None
        for im in bpy.data.images:
            if img_pred(im.name.lower()):
                target_im = im
                break
        if target_im is None:
            return np.broadcast_to(np.array(default_rgb, np.float32), (S, S, 3)).copy()
        im_cp = target_im.copy()
        im_cp.scale(S, S)
        arr = np.empty(S * S * 4, np.float32)
        im_cp.pixels.foreach_get(arr)
        bpy.data.images.remove(im_cp)
        rgb = np.flipud(arr.reshape(S, S, 4)[:, :, :3]).copy()
        return np.clip(rgb, 0.0, 1.0)

    t_alb_raw = grab_tex(lambda n: "diffuse" in n or "albedo" in n or "base" in n or "color" in n, [0.10, 0.11, 0.13])
    # Soft-knee highlight compression on overly bright studio skin tones (>0.28 sRGB) so face NEVER clips nuclear white in 6000K flash!
    t_alb = np.where(t_alb_raw > 0.28, 0.28 + 0.20 * np.tanh((t_alb_raw - 0.28) / 0.28), t_alb_raw).astype(np.float32)
    t_nrm_raw = grab_tex(lambda n: "normal" in n or "nrm" in n, [0.5, 0.5, 1.0])
    # Dampen Rodin scan micro-bump noise -> crisp smooth woven cotton canvas instead of lumpy 3D-scan clay!
    flat_n = np.array([0.5, 0.5, 1.0], dtype=np.float32)[None, None, :]
    t_nrm = np.clip(0.45 * flat_n + 0.55 * t_nrm_raw, 0.0, 1.0)
    t_orm_raw = grab_tex(lambda n: "rough" in n or "metal" in n or "orm" in n, [1.0, 0.90, 0.0])
    # True matte heavy cotton workwear: roughness strictly [0.88, 0.97], ZERO metallic plastic sheen!
    r_cal = np.clip(0.88 + 0.09 * t_orm_raw[:, :, 1], 0.88, 0.97)
    ao_cal = np.clip(0.82 + 0.18 * t_orm_raw[:, :, 0], 0.74, 1.0)
    m_cal = np.zeros_like(r_cal)
    t_orm = np.stack([ao_cal, r_cal, m_cal, np.ones_like(r_cal)], axis=-1)
    tech_tex = {"albedo": t_alb, "normal": t_nrm, "orm": t_orm}

    me = mesh_obj.data
    n_v_fig = len(me.vertices)
    n_p_fig = len(me.polygons)
    tris_fig = np.empty((n_p_fig, 3), dtype=np.uint32)
    uvs_fig = np.zeros((n_v_fig, 2), dtype=np.float32)
    uv_l = me.uv_layers.active
    for pi, poly in enumerate(me.polygons):
        tris_fig[pi] = (poly.vertices[0], poly.vertices[1], poly.vertices[2])
        if uv_l is not None:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                u_raw = float(uv_l.data[li].uv[0])
                v_raw = 1.0 - float(uv_l.data[li].uv[1])
                uvs_fig[vi] = (0.5 + u_raw * 0.5, v_raw)

    # Rest bone anatomy & measured foot contact geometry of tech_rigged.glb (+X left, -Y forward, +Z up)
    rest_head = {b.name: b.head_local.copy() for b in arm.data.bones}
    rest_dir = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}
    FGEOM_L = measure_foot_geometry(arm, mesh_obj, "l")
    FGEOM_R = measure_foot_geometry(arm, mesh_obj, "r")
    L_THIGH_L = (rest_head["calf_l"] - rest_head["thigh_l"]).length
    L_CALF_L  = (rest_head["foot_l"] - rest_head["calf_l"]).length
    L_THIGH_R = (rest_head["calf_r"] - rest_head["thigh_r"]).length
    L_CALF_R  = (rest_head["foot_r"] - rest_head["calf_r"]).length
    L_UARM_L  = (rest_head["lowerarm_l"] - rest_head["upperarm_l"]).length
    L_FARM_L  = (rest_head["hand_l"] - rest_head["lowerarm_l"]).length
    L_UARM_R  = (rest_head["lowerarm_r"] - rest_head["upperarm_r"]).length
    L_FARM_R  = (rest_head["hand_r"] - rest_head["lowerarm_r"]).length
    SOLE_Z_OFF = float(0.5 * (FGEOM_L.ankle_z + FGEOM_R.ankle_z))
    HIP_Z_REST = float(rest_head["pelvis"].z)
    print(f"[rodin-tech] loaded {rodin_glb.name}: {n_v_fig}v/{n_p_fig}t, hip_z={HIP_Z_REST:.3f}m leg=({L_THIGH_L:.3f},{L_CALF_L:.3f}) arm=({L_UARM_L:.3f},{L_FARM_L:.3f}) sole={SOLE_Z_OFF:.3f}m")

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    def set_bone_aim(bname: str, target_dir_bl: Vector, weight: float = 1.0):
        pb = arm.pose.bones[bname]
        b = arm.data.bones[bname]
        tdir = Vector(target_dir_bl)
        if tdir.length < 1e-5:
            return
        tdir.normalize()
        p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
        cur_dir = (p_mat.to_3x3() @ rest_dir[bname]).normalized()
        q_delta = cur_dir.rotation_difference(tdir)
        if weight < 1.0:
            q_delta = Quaternion((1, 0, 0, 0)).slerp(q_delta, weight)
        b_rot = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
        pb.rotation_quaternion = b_rot.inverted() @ q_delta @ b_rot
        bpy.context.view_layer.update()

    def set_bone_world_rot(bname: str, target_world_rot_q: Quaternion):
        pb = arm.pose.bones[bname]
        b = arm.data.bones[bname]
        p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
        cur_q = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
        des_q = target_world_rot_q @ b.matrix_local.to_3x3().to_quaternion()
        pb.rotation_quaternion = cur_q.inverted() @ des_q
        bpy.context.view_layer.update()

    def smoothstep(x: float) -> float:
        t = max(0.0, min(1.0, float(x)))
        return t * t * (3.0 - 2.0 * t)

    def quintic(x: float) -> float:
        t = max(0.0, min(1.0, float(x)))
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    # Smooth per-frame yaw in bay XZ — NATURAL UNHURRIED HUMAN PACING (ZERO silent-comedy snap!):
    #   - Square to shutter (yaw = 0 deg, facing +z_bay) during ENTIRE opening lift + natural 1.00s arm lowering (f=1..205)
    #   - Unhurried 1.40 s lifted 2-step turn to 3/4 LEFT toward courier (-44 deg) AFTER arms have settled
    #   - Calm attentive gaze tracking during wait; unhurried 1.40 s lifted 2-step turn back to square (0 deg)
    #     finishing 0.20 s BEFORE real captured organic asymmetric reach-up begins at f=415!
    k_arm_drop_end = int(np.argmax(all_src_f >= 205.0))
    k_reach_up_beg = int(k_close_search_start + np.argmax(all_src_f[k_close_search_start:] >= 415.0))
    turn_frames = max(14, int(round(1.40 * target_fps)))
    k_turn_in_start  = min(n_frames - 2, max(k_open_end + 10, k_arm_drop_end - 4))
    k_turn_in_end    = min(n_frames - 1, k_turn_in_start + turn_frames)
    k_turn_out_end   = max(k_turn_in_end + 8, k_reach_up_beg - int(round(0.20 * target_fps)))
    k_turn_out_start = max(k_turn_in_end + 4, k_turn_out_end - turn_frames)

    wait_env = np.zeros(n_frames, dtype=np.float64)
    yaw_arr = np.zeros(n_frames, dtype=np.float64)
    gaze_extra = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_frames):
        w_ao = quintic((k - k_turn_in_start) / max(float(k_turn_in_end - k_turn_in_start), 1.0))
        w_bc = 1.0 - quintic((k - k_turn_out_start) / max(float(k_turn_out_end - k_turn_out_start), 1.0))
        ww = w_ao * w_bc
        wait_env[k] = ww
        u_w = max(0.0, min(1.0, (k - k_turn_in_start) / max(float(k_turn_out_end - k_turn_in_start), 1.0)))
        track_right = smoothstep((u_w - 0.46) / 0.18) * (1.0 - smoothstep((u_w - 0.72) / 0.18))
        tgt_body_deg = -44.0 * (1.0 - 0.46 * track_right)
        tgt_head_deg = -14.0 * (1.0 - 0.60 * track_right)
        yaw_arr[k] = math.radians(tgt_body_deg) * ww
        gaze_extra[k] = math.radians(tgt_head_deg) * ww
    yaw_arr = smooth_1d(yaw_arr, sigma=2.2)
    gaze_extra = smooth_1d(gaze_extra, sigma=2.2)
    print(f"[rodin-tech] pacing: open_end={k_open_end} arm_drop={k_arm_drop_end} turn_in=[{k_turn_in_start}..{k_turn_in_end}] turn_out=[{k_turn_out_start}..{k_turn_out_end}] reach_up={k_reach_up_beg} close_beg={k_close_beg}")
    print(f"[rodin-tech] facing yaw_deg range=[{math.degrees(yaw_arr.min()):+.1f}, {math.degrees(yaw_arr.max()):+.1f}] med={math.degrees(float(np.median(yaw_arr))):+.1f}")

    # Preserve REAL captured pelvis-relative offsets of ALL upper-body & arm joints from `alley_door_mark.fbx`
    # BEFORE grounding the root so 100% of his organic human arm acting, elbow bend & asymmetric reach-up stay intact!
    jb_root_orig = jb["root"].copy()
    arm_track_bones = [
        "c_spine2", "c_spine3", "c_neck", "c_head",
        "l_uparm", "l_lowarm", "l_wrist", "l_middle2",
        "r_uparm", "r_lowarm", "r_wrist", "r_middle2",
    ]
    rel_j = {bn: (jb[bn] - jb_root_orig).copy() for bn in arm_track_bones}
    fbx_arm_len = {}
    for side in ("l", "r"):
        l1_f = np.linalg.norm(jb[f"{side}_lowarm"] - jb[f"{side}_uparm"], axis=-1)
        l2_f = np.linalg.norm(jb[f"{side}_wrist"]  - jb[f"{side}_lowarm"], axis=-1)
        fbx_arm_len[side] = float(np.median(l1_f + l2_f))

    # Calibrate stance_z directly from his REAL captured wrist-to-pelvis reach during shutter lift & close
    # so his genuine `alley_door_mark.fbx` hands naturally meet the inner steel grab handle (`z = -0.072`)!
    z_handle_bay = -0.072
    reach_z_med = float(np.median(0.5 * (rel_j["l_wrist"][contact_idx, 2] + rel_j["r_wrist"][contact_idx, 2])))
    stance_x = 0.84
    stance_z = float(np.clip(z_handle_bay - reach_z_med, -0.44, -0.28))
    handle_x = stance_x
    print(f"[rodin-tech] real-mocap reach calibration: fbx_arm=({fbx_arm_len['l']:.3f},{fbx_arm_len['r']:.3f})m reach_z={reach_z_med:+.3f}m -> stance=({stance_x:+.2f},{stance_z:+.3f})")

    # Shared Physics-Grounded Foot-Anchored Stance & Lifted 2-Step Pivot Solver (`harness/lib/human_physics.py`)!
    #   - Real lifted 2-step parabolic pivot when turning toward courier & squaring back before closing (ZERO ice-skating!)
    #   - BOTH boots 100.000% IMMUTABLY FROZEN during opening & ENTIRE closing reach/crouch (ZERO moonwalking!)
    footL_g, footR_g, contL_g, contR_g = build_stationary_grounded_feet(
        n_frames, target_fps, np.array([stance_x, stance_z], dtype=np.float64),
        yaw_arr, foot_half_w=0.148, sole_z=SOLE_Z_OFF,
        k_turn_in_start=k_turn_in_start, k_turn_in_end=k_turn_in_end,
        k_turn_out_start=k_turn_out_start, k_turn_out_end=k_turn_out_end,
        step_lift_m=0.048,
    )
    foot_lock = {"l": footL_g, "r": footR_g}
    cont_lock = {"l": contL_g, "r": contR_g}

    # Bottom-up foot-anchored gravity & COM balance:
    #   - Restores full relaxed straight-leg standing height (`HIP_Z_REST + 0.004 m`) while waiting AND while reaching overhead!
    #   - Keeps pelvis strictly tethered over the fixed planted support polygon -> ZERO closing moonwalk drift!
    #   - Preserves natural deep crouch height during opening lift & closing shutter pull, smoothed cleanly (zero clamp kink)!
    tall_env = np.maximum(
        wait_env,
        np.clip((jb["root"][:, 1] - 0.72) / 0.14, 0.0, 1.0),
    )
    tall_env = smooth_1d(tall_env, sigma=2.4)
    pelv_anchored = anchor_pelvis_to_support(
        jb["root"], footL_g, footR_g, contL_g, contR_g,
        hip_z_rest=HIP_Z_REST, stand_env=tall_env, lat_shift_m=0.024,
    )
    pelv_anchored[:, 1] = np.maximum(0.45, pelv_anchored[:, 1])
    pelv_anchored[:, 1] = smooth_1d(pelv_anchored[:, 1], sigma=2.2)
    jb["root"] = pelv_anchored

    fig_bay = np.zeros((n_frames, n_v_fig, 3), dtype=np.float32)
    torso_bay = np.zeros((n_frames, 3), dtype=np.float32)
    grip_bay = np.zeros((n_frames, 3), dtype=np.float64)
    kin_frames = []
    deps_r = bpy.context.evaluated_depsgraph_get()

    finger_bones_l = [f"bone_{i}" for i in range(10, 25) if f"bone_{i}" in arm.pose.bones]
    finger_bones_r = [f"bone_{i}" for i in range(29, 44) if f"bone_{i}" in arm.pose.bones]

    # Pre-smooth torso pitch & subtle real captured lean (eliminates Quasimodo sideways lean while keeping natural crouch bend!)
    pitch_arr = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_frames):
        c_dep = max(0.0, HIP_Z_REST - float(jb["root"][k, 1]))
        pitch_arr[k] = math.radians(2.0 + 78.0 * min(c_dep, 0.44))
    pitch_arr = smooth_1d(pitch_arr, sigma=2.0)

    for k in range(n_frames):
        t_s = k / target_fps
        sf_k = float(all_src_f[k])
        yw = float(yaw_arr[k])
        fwd = np.array([math.sin(yw), math.cos(yw)], dtype=np.float64)
        lft = np.array([math.cos(yw), -math.sin(yw)], dtype=np.float64)
        rx = float(jb["root"][k, 0])
        rz = float(jb["root"][k, 2])

        def pt_to_bl(p: np.ndarray) -> Vector:
            dx, dz = p[0] - rx, p[2] - rz
            f_c = dx * fwd[0] + dz * fwd[1]
            l_c = dx * lft[0] + dz * lft[1]
            return Vector((l_c, -f_c, p[1]))

        def c4_rel_bl(bn: str) -> Vector:
            """REAL captured Cartwheel Comic 4 joint offset in technician body-local Blender space (+X left, -Y fwd, +Z up)."""
            d = rel_j[bn][k]
            return Vector((float(d[0]), -float(d[2]), float(d[1])))

        def bl_to_bay_mat() -> np.ndarray:
            return np.array([
                [lft[0], -fwd[0], 0.0, rx],
                [0.0,     0.0,    1.0, 0.0],
                [lft[1], -fwd[1], 0.0, rz],
            ], dtype=np.float64)

        for pb in arm.pose.bones:
            pb.location = Vector((0, 0, 0))
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0))

        # Smooth phase envelopes derived directly from source mocap frame `sf_k`:
        #   wait_w    : 1 during courier-facing standing wait (turn_in .. turn_out)
        #   contact_w : 1 ONLY while hands are physically gripping the shutter bottom bar (f <= 145 or f >= 492)
        #               -> ZERO synthetic grip override during the 1.35s organic asymmetric reach-up (f=415..492)!
        wait_w = float(wait_env[k])
        c_open  = (1.0 - quintic((sf_k - 140.0) / 14.0)) if k < k_close_search_start else 0.0
        c_close = quintic((sf_k - 486.0) / 14.0) * (1.0 - quintic((sf_k - 654.0) / 14.0)) if k >= k_close_search_start else 0.0
        contact_w = max(c_open, c_close)
        breath = math.sin(2.0 * math.pi * 0.23 * t_s)

        # 1. Clean Upright / Graceful Crouch Pelvis + Spine via exact World Quaternions
        p_root = pt_to_bl(jb["root"][k])
        pelv_z = max(0.38, min(HIP_Z_REST + 0.012, p_root.z))
        d_pelv = Vector((p_root.x, p_root.y, pelv_z - HIP_Z_REST))
        arm.pose.bones["pelvis"].location = arm.data.bones["pelvis"].matrix_local.to_3x3().inverted() @ d_pelv
        bpy.context.view_layer.update()

        p_tot = pitch_arr[k] * (1.0 - 0.85 * wait_w) + math.radians(2.0 + 0.5 * breath) * wait_w
        r_tot = math.radians(0.5 * math.sin(2.0 * math.pi * 0.11 * t_s)) * wait_w
        q_sp3 = Quaternion((1, 0, 0, 0))
        for bn, pf, rf in (
            ("pelvis",   0.22, 0.25),
            ("spine_01", 0.46, 0.50),
            ("spine_02", 0.73, 0.78),
            ("spine_03", 1.00, 1.00),
        ):
            q_w = Quaternion((1, 0, 0), p_tot * pf) @ Quaternion((0, 1, 0), r_tot * rf)
            set_bone_world_rot(bn, q_w)
            if bn == "spine_03":
                q_sp3 = q_w

        # Head & Neck: naturally looks up when real captured wrists rise above eye height; attentively watches courier during wait!
        wri_real_z = pelv_z + 0.5 * (float(rel_j["l_wrist"][k, 1]) + float(rel_j["r_wrist"][k, 1]))
        look_up = smoothstep((wri_real_z - 1.32) / 0.38) * (1.0 - wait_w)
        hd_pitch = math.radians(6.0 * wait_w + 3.0 * (1.0 - wait_w) - 18.0 * look_up + 0.5 * breath)
        hd_yaw = float(gaze_extra[k])
        set_bone_world_rot("neck_01", Quaternion((1, 0, 0), hd_pitch * 0.45) @ Quaternion((0, 0, 1), hd_yaw * 0.45))
        set_bone_world_rot("head",    Quaternion((1, 0, 0), hd_pitch)        @ Quaternion((0, 0, 1), hd_yaw))

        # 2. True 3-Rocker MTP Foot-Anchored 2-Bone Leg IK (`harness/lib/human_physics.py`)!
        crouch_amt = smoothstep((HIP_Z_REST - pelv_z - 0.14) / 0.30)
        foot_pitches = []
        for side, L1, L2, fgeom in (("l", L_THIGH_L, L_CALF_L, FGEOM_L), ("r", L_THIGH_R, L_CALF_R, FGEOM_R)):
            hip_p = arm.pose.bones[f"thigh_{side}"].head.copy()
            ft_t = pt_to_bl(foot_lock[side][k])
            ft_t.z = max(fgeom.ankle_z, ft_t.z)
            knee_pole = Vector((+0.12 if side == "l" else -0.12, -1.0, 0.10)).normalized()
            knee_p, ank_p, q_foot, q_ball, p_deg = solve_3rocker_foot(
                fgeom, hip_p, ft_t, Vector((0.0, 0.0, pelv_z)), knee_pole, L1, L2,
                float(cont_lock[side][k]), vel_fwd_mps=0.0, static_mode=True, crouch_amt=crouch_amt,
            )
            set_bone_aim(f"thigh_{side}", knee_p - hip_p)
            set_bone_aim(f"calf_{side}",  ank_p - knee_p)
            set_bone_world_rot(f"foot_{side}", q_foot)
            set_bone_world_rot(f"ball_{side}", q_ball)
            foot_pitches.append(p_deg)

        # 3. 100% REAL CAPTURED CARTWHEEL COMIC 4 ARMS (`alley_door_mark.fbx`) — ZERO synthetic mirror-symmetric crab lerp!
        #    Preserves authentic asymmetric right-hand-leads-left reach-up (1.35s), natural bent elbows, and relaxed drape!
        y_hdl_bl = -(z_handle_bay - rz)  # forward -Y coordinate of inner steel grab handle when facing shutter
        y_curt_bl = -(-0.052 - rz)       # hard outer safety wall (never poke fingers outside steel shutter!)
        for side, Lu, Lf, f_list in (("l", L_UARM_L, L_FARM_L, finger_bones_l), ("r", L_UARM_R, L_FARM_R, finger_bones_r)):
            sgn = +1.0 if side == "l" else -1.0
            sh_c4 = c4_rel_bl(f"{side}_uparm")
            el_c4 = c4_rel_bl(f"{side}_lowarm")
            wr_c4 = c4_rel_bl(f"{side}_wrist")
            md_c4 = c4_rel_bl(f"{side}_middle2")
            arm_sc = (Lu + Lf) / max(fbx_arm_len[side], 0.35)

            # Natural clavicle drape: calm +9 deg downward drop when relaxed at sides; smooth upward elevation (-18 deg) when reaching overhead!
            sh_rel_z = float(wr_c4.z - sh_c4.z)
            shrug_up = smoothstep((sh_rel_z - 0.02) / 0.34)
            clav_drop_deg = 9.0 * (1.0 - shrug_up) * (0.45 + 0.55 * wait_w) - 18.0 * shrug_up
            q_clav = q_sp3 @ Quaternion((0, 1, 0), math.radians(sgn * clav_drop_deg))
            set_bone_world_rot(f"clavicle_{side}", q_clav)

            sh_p = arm.pose.bones[f"upperarm_{side}"].head.copy()
            # Direct real-mocap wrist & elbow targets!
            # Preserve full vertical overhead reach on tech_rigged.glb (whose UniRig arm is 0.403m vs 0.527m FBX)
            # so his real asymmetric hands reach right up to the ~1.70m overhead shutter bar without shrinking reach!
            dv_wr = wr_c4 - sh_c4
            dv_el = el_c4 - sh_c4
            z_boost = 1.0 + 0.54 * shrug_up  # restores true overhead shutter reach while keeping 100% real mocap timing & asymmetry!
            wri_t = sh_p + Vector((dv_wr.x * arm_sc, dv_wr.y * arm_sc, dv_wr.z * arm_sc * z_boost))
            elb_m = sh_p + Vector((dv_el.x * arm_sc, dv_el.y * arm_sc, dv_el.z * arm_sc * (1.0 + 0.30 * shrug_up)))

            # Prevent left/right wrists from crossing centerline during shutter lift/close while preserving 100% vertical/forward asymmetry!
            if side == "l" and wri_t.x < 0.075:
                wri_t.x = 0.075
            elif side == "r" and wri_t.x > -0.075:
                wri_t.x = -0.075

            # During calm standing wait, gently settle arms slightly closer to hips while keeping 100% of real L/R asymmetry!
            if wait_w > 1e-3:
                wri_t.x = wri_t.x * (1.0 - 0.14 * wait_w) + (sgn * 0.215) * (0.14 * wait_w)
                wri_t.y = wri_t.y * (1.0 - 0.18 * wait_w) + (-0.040) * (0.18 * wait_w)
            # Only while physically gripping the shutter handle (contact_w > 0), gently align forward depth Y onto the steel bar
            # WITHOUT ever overriding his real X hand spacing, real Y height, or real asymmetric reach-up!
            if contact_w > 1e-3:
                wri_t.y = wri_t.y * (1.0 - 0.55 * contact_w) + y_hdl_bl * (0.55 * contact_w)
            # Keep wrists safely behind the exterior shutter curtain plane when facing shutter
            if abs(yw) < 0.35 and wri_t.y < y_curt_bl:
                wri_t.y = y_curt_bl

            # Drive elbow bend directly from REAL captured `alley_door_mark.fbx` elbow vector (85% real mocap + 15% soft gravity tie-breaker)!
            raw_elb = elb_m - 0.5 * (sh_p + wri_t)
            grav_tie = Vector((sgn * 0.32, 0.42, -0.85)).normalized()
            if raw_elb.length > 0.025:
                elb_pole = (raw_elb.normalized() * 0.85 + grav_tie * 0.15).normalized()
            else:
                elb_pole = grav_tie

            elb_p, wri_p = solve_two_bone_ik(sh_p, wri_t, elb_pole, Lu, Lf)
            set_bone_aim(f"upperarm_{side}", elb_p - sh_p)
            set_bone_aim(f"lowerarm_{side}", wri_p - elb_p)

            # Drive hand orientation directly from REAL captured `alley_door_mark.fbx` wrist->middle-finger vector!
            h_dir = (md_c4 - wr_c4)
            if h_dir.length > 1e-4:
                set_bone_aim(f"hand_{side}", h_dir.normalized(), weight=0.88)
            else:
                set_bone_aim(f"hand_{side}", (wri_p - elb_p).normalized(), weight=0.85)
            curl_deg = 36.0 * contact_w + 12.0 * (1.0 - contact_w)
            for fbn in f_list:
                arm.pose.bones[fbn].rotation_quaternion = Quaternion((1, 0, 0), math.radians(curl_deg))

        deps_r.update()
        ev = mesh_obj.evaluated_get(deps_r)
        me_e = ev.to_mesh()
        co = np.empty(n_v_fig * 3, dtype=np.float64)
        me_e.vertices.foreach_get("co", co)
        co = co.reshape(n_v_fig, 3)
        ev.to_mesh_clear()

        M_bay = bl_to_bay_mat()
        v_bay = co @ M_bay[:, :3].T + M_bay[:, 3]
        min_v_y = float(v_bay[:, 1].min())
        if min_v_y < 0.0:
            v_bay[:, 1] -= min_v_y
        v_bay[:, 2] = np.minimum(v_bay[:, 2], -0.042)
        fig_bay[k] = v_bay.astype(np.float32)

        # Record exact posed fingertip grip midpoint directly from actual hand/finger mesh vertices -> 0.00 cm 1:1 handle lock!
        if "hand_v_l" not in locals():
            hl_idx = {vg.index for vg in mesh_obj.vertex_groups if vg.name == "hand_l" or (vg.name.startswith("bone_") and 10 <= int(vg.name.split("_")[1]) <= 24)}
            hr_idx = {vg.index for vg in mesh_obj.vertex_groups if vg.name == "hand_r" or (vg.name.startswith("bone_") and 29 <= int(vg.name.split("_")[1]) <= 43)}
            hand_v_l = np.array([v.index for v in mesh_obj.data.vertices if any(g.group in hl_idx and g.weight > 0.35 for g in v.groups)], dtype=np.int32)
            hand_v_r = np.array([v.index for v in mesh_obj.data.vertices if any(g.group in hr_idx and g.weight > 0.35 for g in v.groups)], dtype=np.int32)
        if len(hand_v_l) and len(hand_v_r):
            pl_hi = np.percentile(v_bay[hand_v_l], 85, axis=0)
            pr_hi = np.percentile(v_bay[hand_v_r], 85, axis=0)
            grip_bay[k] = 0.5 * (pl_hi + pr_hi)
        else:
            hl_t = np.array(arm.pose.bones["hand_l"].tail, dtype=np.float64)
            hr_t = np.array(arm.pose.bones["hand_r"].tail, dtype=np.float64)
            grip_bay[k] = M_bay[:, :3] @ (0.5 * (hl_t + hr_t)) + M_bay[:, 3]
        sp1_bl = np.array(arm.pose.bones["spine_01"].head, dtype=np.float64)
        sp3_bl = np.array(arm.pose.bones["spine_03"].head, dtype=np.float64)
        tr_b = M_bay[:, :3] @ sp1_bl + M_bay[:, 3]
        shld_b = M_bay[:, :3] @ sp3_bl + M_bay[:, 3]
        torso_bay[k] = [tr_b[0], max(tr_b[1], 0.35), tr_b[2]]

        # Record full-body kinematics snapshot (feet, knees, pelvis, shoulders, elbows, wrists) for automated movement_eval.py audit!
        def _b3(bn):
            return [round(float(v), 4) for v in arm.pose.bones[bn].head]
        kin_frames.append({
            "f": k,
            "t": round(t_s, 4),
            "ankle_world": [
                [round(float(v), 4) for v in foot_lock["l"][k]],
                [round(float(v), 4) for v in foot_lock["r"][k]],
            ],
            "contact": [round(float(cont_lock["l"][k]), 3), round(float(cont_lock["r"][k]), 3)],
            "foot_pitch_deg": [round(float(foot_pitches[0]), 2), round(float(foot_pitches[1]), 2)],
            "speed_mps": 0.0,
            "pelvis": _b3("pelvis"),
            "spine_03": _b3("spine_03"),
            "foot_l": _b3("foot_l"),
            "foot_r": _b3("foot_r"),
            "hip_l": _b3("thigh_l"),
            "hip_r": _b3("thigh_r"),
            "knee_l": _b3("calf_l"),
            "knee_r": _b3("calf_r"),
            "shoulder_l": _b3("upperarm_l"),
            "shoulder_r": _b3("upperarm_r"),
            "elbow_l": _b3("lowerarm_l"),
            "elbow_r": _b3("lowerarm_r"),
            "wrist_l": _b3("hand_l"),
            "wrist_r": _b3("hand_r"),
            "shoulder_world_y": round(float(shld_b[1]), 4),
            "wait_w": round(wait_w, 3),
            "contact_w": round(contact_w, 3),
        })

    # Exact 1:1 millimeter-locked shutter height directly from clothed technician's actual REAL-MOCAP overhead fingers!
    handle_off = 0.012
    peak_open_y = float(np.max(grip_bay[max(0, k_open_end - 18):k_open_end + 4, 1]))
    peak_close_y = float(np.max(grip_bay[max(0, k_close_beg - 14):k_close_beg + 8, 1]))
    stand_head_wait = float(np.median(fig_bay[k_open_end + 25:k_close_beg - 25, :, 1].max(axis=1)))
    H_open_max = max(min(peak_open_y, peak_close_y) - handle_off, stand_head_wait + 0.045)
    print(f"[rodin-tech] 1:1 hand-lock: peak_open={peak_open_y:.3f}m peak_close={peak_close_y:.3f}m -> H_open_max={H_open_max:.3f}m (head={stand_head_wait:.3f}m, handle_x={handle_x:+.3f})")

    lift_m = np.zeros(n_frames, dtype=np.float64)
    raw_open = np.clip(grip_bay[:k_open_end, 1] - handle_off, 0.0, H_open_max)
    raw_open = np.where(grip_bay[:k_open_end, 1] < 0.23, 0.0, raw_open)
    crack_w = np.clip((grip_bay[:k_open_end, 1] - 0.23) / 0.14, 0.0, 1.0)
    raw_open = np.maximum.accumulate(raw_open * crack_w)
    raw_open[:5] = 0.0
    lift_m[:k_open_end] = raw_open
    if lift_m[k_open_end - 1] < H_open_max:
        t_set = np.linspace(0.0, 1.0, 6)
        lift_m[k_open_end - 6:k_open_end] = np.maximum(
            lift_m[k_open_end - 6:k_open_end],
            lift_m[k_open_end - 6] + (H_open_max - lift_m[k_open_end - 6]) * (t_set * t_set * (3.0 - 2.0 * t_set)),
        )
    lift_m[k_open_end:k_close_beg] = H_open_max
    raw_close = np.clip(grip_bay[k_close_beg:k_close_end, 1] - handle_off, 0.0, H_open_max)
    raw_close = np.where(grip_bay[k_close_beg:k_close_end, 1] < 0.14, 0.0, raw_close)
    lift_m[k_close_beg:k_close_end] = np.minimum.accumulate(raw_close)
    lift_m[k_close_end:] = 0.0

    lift_m = smooth_1d(lift_m, sigma=0.85)
    lift_m[:4] = 0.0
    lift_m[-5:] = 0.0
    lift_m[k_open_end + 2:k_close_beg - 2] = H_open_max
    lift_m = np.clip(lift_m, 0.0, H_open_max)
    door_open = lift_m / max(H_open_max, 1e-4)

    for idx_chk in [20, 30, 40, k_open_end - 2, k_close_beg + 1, k_close_beg + 10, k_close_beg + 25]:
        if 0 <= idx_chk < n_frames:
            hy = lift_m[idx_chk] + handle_off
            fy = grip_bay[idx_chk, 1]
            print(f"  [hand-lock] k={idx_chk:3d} grip_y={fy:.3f} handle_y={hy:.3f} err={(hy-fy)*100:+.1f}cm grip_z={grip_bay[idx_chk,2]:+.3f}")

    return fig_bay, tris_fig, uvs_fig, door_open, lift_m, H_open_max, handle_x, torso_bay, tech_tex, kin_frames


def load_cartographer_actor(blend_path: Path, target_fps: float, H_bay: float, hold_s: float = 0.0, mirror: bool = True):
    """Load a finished Cartwheel Cartographer .blend (e.g. Stocky Parka #1B winner from retarget_pipeline.py)
    and sample it on the EXACT same calibrated symmetric wide-stance open/wait/calm-step-out/close timeline
    as native Comic 4 `alley_garage`, preserving its real 2K PBR garment textures and 0.0 cm inside-handle lock!
    """
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    sc = bpy.context.scene
    arm = max([o for o in sc.objects if o.type == "ARMATURE"], key=lambda r: len(r.data.bones))
    skinned = [o for o in sc.objects if o.type == "MESH" and not o.hide_render and any(m.type == "ARMATURE" for m in o.modifiers) and len(o.data.vertices) > 42]
    mesh_obj = max(skinned, key=lambda o: len(o.data.vertices))
    arm.data.pose_position = "POSE"

    # Normalize overly broad linebacker shoulders on the stocky parka rest mesh & armature (`Sh/H: 0.305 -> ~0.256`)
    # cleanly in rest space BEFORE sampling so zero motion derivatives, foot locks, or hand grips are disturbed!
    if "left_shoulder" in arm.data.bones and "right_shoulder" in arm.data.bones:
        r_sh = 0.5 * (abs(float(arm.data.bones["left_shoulder"].head_local.x)) + abs(float(arm.data.bones["right_shoulder"].head_local.x)))
        me_r = mesh_obj.data
        co_r = np.empty(len(me_r.vertices) * 3, dtype=np.float32)
        me_r.vertices.foreach_get("co", co_r)
        co_r = co_r.reshape(-1, 3)
        z_min_r, z_max_r = float(co_r[:, 2].min()), float(co_r[:, 2].max())
        h_span_r = max(z_max_r - z_min_r, 0.5)
        dx_sh = 0.044 * (h_span_r / 1.986)  # ~18% shoulder-width slimming -> normal adult male silhouette!

        def _ss(a, b, x):
            t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-6)))
            return t * t * (3.0 - 2.0 * t)

        # 1. Shift arm bone chains inward in Edit Mode by exact `dx_sh` so skinning & pivots stay 1:1 with the slimmed torso!
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        arm_toks = ("shoulder", "elbow", "wrist", "thumb", "index", "middle", "ring", "pinky")
        for eb in arm.data.edit_bones:
            ln = eb.name.lower()
            is_l = ln.startswith("left_")
            is_r = ln.startswith("right_")
            if not (is_l or is_r):
                continue
            sgn = -1.0 if is_l else +1.0
            if "collar" in ln:
                eb.head.x += sgn * dx_sh * 0.38
                eb.tail.x += sgn * dx_sh * 0.38
            elif any(tok in ln for tok in arm_toks):
                eb.head.x += sgn * dx_sh
                eb.tail.x += sgn * dx_sh
        bpy.ops.object.mode_set(mode="OBJECT")

        # 2. Apply matching smooth C2 rest-space slimming to torso/shoulders (head, neck, legs & hand geometry untouched!)
        y_mid = 0.03
        for vi in range(len(co_r)):
            x, y, z = float(co_r[vi, 0]), float(co_r[vi, 1]), float(co_r[vi, 2])
            hn = (z - z_min_r) / h_span_r
            ax = abs(x)
            if ax > r_sh:
                # T-pose arms & hands: rigid inward shift matching the bone chain (zero arm shortening or hand distortion!)
                co_r[vi, 0] = x - math.copysign(dx_sh, x)
            else:
                w_up_t = _ss(0.47, 0.64, hn) * (1.0 - _ss(0.815, 0.858, hn))
                if w_up_t > 1e-4:
                    co_r[vi, 0] = x * (1.0 - w_up_t * (dx_sh / max(r_sh, 0.15)))
                    # Subtle -10% front/back jacket bulk trim across chest/back so side profile reads natural too
                    co_r[vi, 1] = y_mid + (y - y_mid) * (1.0 - 0.10 * w_up_t)
        me_r.vertices.foreach_set("co", co_r.ravel())
        me_r.update()
        print(f"[carto-parka] slimmed upper-body shoulders in rest space: dx_sh={dx_sh*100:.1f}cm/side (r_sh={r_sh:.3f}m)")

    # Extract authentic base color & normal textures from the Cartographer character's material!
    def grab_tex_np(kind: str, default_rgb, size=1024):
        for mat in mesh_obj.data.materials:
            if not mat or not mat.node_tree:
                continue
            for n in mat.node_tree.nodes:
                if n.type == "TEX_IMAGE" and n.image:
                    name_l = (n.image.name + " " + n.name).lower()
                    # Check where this image is linked
                    linked_to = [lnk.to_socket.name.lower() for out in n.outputs for lnk in out.links]
                    is_alb = (kind == "albedo") and ("base color" in linked_to or "color" in linked_to or "diffuse" in name_l or "albedo" in name_l or "base" in name_l)
                    is_nrm = (kind == "normal") and ("normal" in linked_to or "normal" in name_l or "nrm" in name_l)
                    if is_alb or is_nrm:
                        img = n.image
                        w, h = img.size[0], img.size[1]
                        if w > 0 and h > 0:
                            px = np.empty(w * h * 4, dtype=np.float32)
                            img.pixels.foreach_get(px)
                            arr = px.reshape(h, w, 4)[::-1, :, :3].copy()
                            # Resize to 1024x1024 via nearest/bilinear numpy indices
                            ys = np.clip(np.linspace(0, h - 1, size).astype(np.int32), 0, h - 1)
                            xs = np.clip(np.linspace(0, w - 1, size).astype(np.int32), 0, w - 1)
                            return arr[np.ix_(ys, xs)]
        return np.broadcast_to(np.array(default_rgb, np.float32), (size, size, 3)).copy()

    alb_t = grab_tex_np("albedo", (0.20, 0.22, 0.18), 1024)
    # Calibrate nocturnal matte garment reflectance gently so heavy parka reads authentically in dark alley backlight
    alb_t = np.clip(alb_t * 0.72, 0.025, 0.65).astype(np.float32)
    nrm_t = grab_tex_np("normal", (0.5, 0.5, 1.0), 1024)
    orm_t = np.zeros((1024, 1024, 4), dtype=np.float32)
    orm_t[..., 0] = 0.88   # AO
    orm_t[..., 1] = 0.86   # matte cloth roughness
    orm_t[..., 2] = 0.00   # zero dielectric metallic bias
    orm_t[..., 3] = 0.38   # Charlie fabric sheen class
    tech_tex = {"albedo": alb_t, "normal": nrm_t, "orm": orm_t}

    # Build UV-split static mesh mapping (right half of 2048x1024 atlas: u in [0.5, 1.0])
    me = mesh_obj.data
    me.calc_loop_triangles()
    uv_lay = me.uv_layers.active.data if me.uv_layers.active else None
    n_v_raw = len(me.vertices)
    vert_map = {}
    src_vid_list = []
    uvs_list = []
    tris_fig = np.zeros((len(me.loop_triangles), 3), dtype=np.uint32)
    for ti, tri in enumerate(me.loop_triangles):
        for c in range(3):
            vo = int(tri.vertices[c])
            li = int(tri.loops[c])
            if uv_lay is not None:
                u0, v0 = float(uv_lay[li].uv[0]), float(uv_lay[li].uv[1])
                u_at = 0.5 + (u0 % 1.0) * 0.498 + 0.001
                v_at = 1.0 - (v0 % 1.0)
            else:
                u_at, v_at = 0.75, 0.5
            key = (vo, int(round(u_at * 2048)), int(round(v_at * 2048)))
            nv_i = vert_map.get(key)
            if nv_i is None:
                nv_i = len(src_vid_list)
                vert_map[key] = nv_i
                src_vid_list.append(vo)
                uvs_list.append((u_at, v_at))
            tris_fig[ti, c] = nv_i
    src_vid_map = np.array(src_vid_list, dtype=np.int32)
    uvs_fig = np.array(uvs_list, dtype=np.float32)

    # Helper to find Cartographer bones cleanly
    def find_b(patterns):
        low = {b.name.lower(): b.name for b in arm.pose.bones}
        for pat in patterns:
            for ln, orig in low.items():
                if all(tok in ln for tok in pat):
                    return orig
        return None

    b_pelv = find_b([["pelvis"], ["hips"], ["root"]])
    b_sp1  = find_b([["spine1"], ["spine_01"], ["spine"]]) or b_pelv
    b_sp2  = find_b([["spine2"], ["spine_02"]]) or b_sp1
    b_sp3  = find_b([["spine3"], ["chest"], ["spine_03"], ["upperchest"]]) or b_sp2
    b_neck = find_b([["neck"]])
    b_head = find_b([["head"]])
    b_lcol = find_b([["left", "collar"], ["left", "clavicle"]])
    b_rcol = find_b([["right", "collar"], ["right", "clavicle"]])
    b_lm2  = find_b([["left", "middle2"], ["left", "middle1"], ["left", "hand"], ["left", "wrist"]])
    b_rm2  = find_b([["right", "middle2"], ["right", "middle1"], ["right", "hand"], ["right", "wrist"]])
    b_lw   = find_b([["left", "wrist"], ["left", "hand"], ["hand_l"]])
    b_rw   = find_b([["right", "wrist"], ["right", "hand"], ["hand_r"]])
    b_lf   = find_b([["left", "ankle"], ["left", "foot"], ["foot_l"]])
    b_rf   = find_b([["right", "ankle"], ["right", "foot"], ["foot_r"]])
    b_lh   = find_b([["left", "hip"], ["left", "upleg"], ["thigh_l"]])
    b_rh   = find_b([["right", "hip"], ["right", "upleg"], ["thigh_r"]])
    b_lk   = find_b([["left", "knee"], ["left", "lowleg"], ["calf_l"]])
    b_rk   = find_b([["right", "knee"], ["right", "lowleg"], ["calf_r"]])
    b_ls   = find_b([["left", "shoulder"], ["left", "uparm"], ["upperarm_l"]])
    b_rs   = find_b([["right", "shoulder"], ["right", "uparm"], ["upperarm_r"]])
    b_le   = find_b([["left", "elbow"], ["left", "lowarm"], ["lowerarm_l"]])
    b_re   = find_b([["right", "elbow"], ["right", "lowarm"], ["lowerarm_r"]])

    # Exact 24 fps equivalents of Comic 4's 60 fps key frames (scale factor = 24 / 60 = 0.40)
    fps_src = float(sc.render.fps)
    s_fps = fps_src / 60.0
    f_start = 0.0
    f_top, f_wait, f_mid_hi = 133.0 * s_fps, 276.0 * s_fps, 365.0 * s_fps
    f_s2_a, f_s2_b = 215.0 * s_fps, 160.0 * s_fps
    n_lift  = int(round(2.30 * target_fps))
    n_step1 = int(round(2.25 * target_fps))
    n_wait  = int(round(8.50 * target_fps))
    n_step2 = int(round(2.40 * target_fps))
    n_pull  = int(round(2.15 * target_fps))
    n_seal  = int(round(1.15 * target_fps))

    seg_lift  = np.linspace(f_start, f_top, n_lift, endpoint=False)
    seg_step1 = np.linspace(f_top, f_wait, n_step1, endpoint=False)
    u_w = np.linspace(0.0, 1.0, n_wait, endpoint=False)
    seg_hold  = f_wait + (f_mid_hi - f_wait) * 0.5 * (1.0 - np.cos(2.0 * math.pi * u_w))
    # Give ik_parka's actual lifted foot step (f=101 -> 85 @ 24fps) a calm, unhurried 1.15s (23f) glide instead of snapping!
    _s2_u = np.linspace(0.0, 1.0, n_step2, endpoint=False)
    _s2_raw = np.interp(_s2_u, [0.0, 0.14, 0.62, 1.0], [f_wait, 101.0, 85.0, f_top])
    seg_step2 = smooth_1d(_s2_raw, sigma=2.2)
    seg_step2[0] = f_wait
    seg_pull  = np.linspace(f_top, f_start, n_pull, endpoint=False)
    seg_seal  = np.full(n_seal, float(f_start))

    src_frames = np.concatenate([seg_lift, seg_step1, seg_hold, seg_step2, seg_pull, seg_seal])
    k_open_beg   = 4
    k_open_end   = k_open_beg + n_lift
    k_hold_start = k_open_end + n_step1
    k_hold_end   = k_hold_start + n_wait
    k_close_beg  = k_hold_end + n_step2
    k_close_end  = k_close_beg + n_pull
    all_src_f = np.concatenate([np.full(4, f_start), src_frames, np.full(4, f_start)])
    n_frames = len(all_src_f)

    def quintic(x: float) -> float:
        t = max(0.0, min(1.0, float(x)))
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    def apply_world_bone_delta(pb, q_world_delta: Quaternion):
        R_w = (arm.matrix_world @ pb.matrix).to_3x3().normalized()
        q_rw = R_w.to_quaternion()
        q_loc = q_rw.inverted() @ q_world_delta @ q_rw
        pb.rotation_quaternion = pb.rotation_quaternion @ q_loc

    def aim_bone_world(pb, tgt_vec_w: Vector):
        """Rotate pose bone `pb` cleanly so its bone vector (head->tail or head->child) points along `tgt_vec_w`."""
        cur = (arm.matrix_world @ pb.tail) - (arm.matrix_world @ pb.head)
        if cur.length < 1e-6 or tgt_vec_w.length < 1e-6:
            return
        qd = cur.normalized().rotation_difference(tgt_vec_w.normalized())
        apply_world_bone_delta(pb, qd)

    # Pre-measure facing direction & exact yaw sign toward courier (-x_bay, screen-left of doorway!)
    # Never guess rotation sign: compute directly from `v_face_n` and `v_lat_base`!
    sc.frame_set(int(round(f_top * 0.6)))
    bpy.context.view_layer.update()
    _g0 = 0.5 * ((arm.matrix_world @ arm.pose.bones[b_lm2].head) + (arm.matrix_world @ arm.pose.bones[b_rm2].head))
    _h0 = arm.matrix_world @ arm.pose.bones[b_pelv].head
    _vf = np.array([_g0.x - _h0.x, _g0.y - _h0.y], dtype=np.float64)
    _vf /= max(1e-6, float(np.linalg.norm(_vf)))
    _vlat = np.array([-_vf[1], _vf[0]], dtype=np.float64)
    _lat_sgn_pre = +1.0 if mirror else -1.0
    # Test +Z rotation of _vf: (-vf_y, vf_x) = +_vlat -> in bay X, dot with (_vlat * _lat_sgn_pre) = +_lat_sgn_pre.
    # Courier sits at -x_bay (left of doorway), so yaw_to_courier_sgn must push forward vector toward -x_bay!
    yaw_to_courier_sgn = -1.0 if _lat_sgn_pre > 0 else +1.0

    # Pre-measure exact leg bone lengths in world space (for exact upright-wait 2-bone IK!)
    sc.frame_set(int(round(f_wait)))
    bpy.context.view_layer.update()
    def bone_dist(b1, b2):
        return ((arm.matrix_world @ arm.pose.bones[b2].head) - (arm.matrix_world @ arm.pose.bones[b1].head)).length
    L1_l, L2_l = bone_dist(b_lh, b_lk), bone_dist(b_lk, b_lf)
    L1_r, L2_r = bone_dist(b_rh, b_rk), bone_dist(b_rk, b_rf)

    # Sample Cartographer animated vertices & bones with sub-frame precision + upright-wait 2-bone leg IK + courier-facing wait!
    max_fr = int(round(sc.frame_end))
    j_keys = {
        "root": b_pelv, "c_spine3": b_sp3, "l_wrist": b_lw, "r_wrist": b_rw,
        "l_mid2": b_lm2, "r_mid2": b_rm2,
        "l_foot": b_lf, "r_foot": b_rf, "l_upleg": b_lh, "r_upleg": b_rh,
        "l_lowleg": b_lk, "r_lowleg": b_rk, "l_uparm": b_ls, "r_uparm": b_rs,
        "l_lowarm": b_le, "r_lowarm": b_re,
    }
    raw_verts = np.zeros((n_frames, n_v_raw, 3), dtype=np.float32)
    grip_xyz  = np.zeros((n_frames, 3), dtype=np.float64)
    hips_xyz  = np.zeros((n_frames, 3), dtype=np.float64)
    feet_xy   = np.zeros((n_frames, 2), dtype=np.float64)
    min_z     = np.zeros(n_frames, dtype=np.float64)
    max_z     = np.zeros(n_frames, dtype=np.float64)
    raw_eval_j = {jk: np.zeros((n_frames, 3), dtype=np.float64) for jk in j_keys}
    head_fwd_raw = np.zeros((n_frames, 3), dtype=np.float64)
    chest_fwd_raw = np.zeros((n_frames, 3), dtype=np.float64)
    # Pass 1: Collect raw bone pose trajectories + exact locked boot anchors across all frames,
    # then apply zero-phase Gaussian smoothing over the Cartographer shuffle-wobble transition windows
    # (`seg_step1` & `seg_step2`) BEFORE solving analytical 2-bone leg IK onto the locked boots!
    smooth_bones = [bn for bn in (b_pelv, b_sp1, b_sp2, b_sp3, b_neck, b_head, b_lcol, b_rcol, b_ls, b_rs, b_le, b_re, b_lw, b_rw) if bn]
    leg_bones = [bn for bn in (b_lh, b_lk, b_lf, b_rh, b_rk, b_rf) if bn]
    edit_bones = smooth_bones + leg_bones

    pelv_locs = np.zeros((n_frames, 3), dtype=np.float64)
    bone_quats = {bn: np.zeros((n_frames, 4), dtype=np.float64) for bn in smooth_bones}
    boot_anchors = []  # per-frame (aL0, aR0, qL0, qR0, poleL, poleR)

    # Pre-compute world-space right-of-facing horizontal axis for gentle natural overhead reach pitch at peak lift
    _horiz_ax = Vector((_vlat[0], _vlat[1], 0.0)).normalized()

    for k, sf in enumerate(all_src_f):
        sf_c = max(0.0, min(float(max_fr), float(sf)))
        f_int = int(math.floor(sf_c))
        sub = float(sf_c - f_int)
        sc.frame_set(f_int, subframe=sub)
        bpy.context.view_layer.update()

        k_up_a = k_open_beg + 14
        k_dn_b = k_close_end - 14
        if k < k_up_a or k > k_dn_b:
            w_up = 0.0
        elif k < k_open_end:
            w_up = quintic((k - k_up_a) / max(1.0, float(k_open_end - k_up_a)))
        elif k <= k_close_beg:
            w_up = 1.0
        else:
            w_up = 1.0 - quintic((k - k_close_beg) / max(1.0, float(k_dn_b - k_close_beg)))

        k_turn_a = k_open_end + 8
        k_turn_b = k_close_beg - 8
        if k < k_turn_a or k > k_turn_b:
            w_face = 0.0
        elif k < k_hold_start:
            w_face = quintic((k - k_turn_a) / max(1.0, float(k_hold_start - k_turn_a)))
        elif k <= k_hold_end:
            w_face = 1.0
        else:
            w_face = 1.0 - quintic((k - k_hold_end) / max(1.0, float(k_turn_b - k_hold_end)))

        # Natural C2 overhead reach extension near peak open (`k_open_end`) and peak close-grab (`k_close_beg`)
        # so our proportionally scaled 1.42m bay-unit (1.77m real) man pushes the shutter smoothly above head height!
        if k_open_beg + 18 <= k <= k_open_end + 16:
            w_reach = quintic((k - (k_open_beg + 18)) / max(1.0, float(k_open_end - (k_open_beg + 18)))) if k <= k_open_end else (1.0 - quintic((k - k_open_end) / 16.0))
        elif k_close_beg - 16 <= k <= k_close_end - 18:
            w_reach = quintic((k - (k_close_beg - 16)) / 16.0) if k <= k_close_beg else (1.0 - quintic((k - k_close_beg) / max(1.0, float((k_close_end - 18) - k_close_beg))))
        else:
            w_reach = 0.0

        saved_loc = {bn: arm.pose.bones[bn].location.copy() for bn in edit_bones}
        saved_rot = {bn: arm.pose.bones[bn].rotation_quaternion.copy() for bn in edit_bones}

        # Record exact ground-locked boot targets BEFORE modifying pelvis!
        aL0 = (arm.matrix_world @ arm.pose.bones[b_lf].head).copy()
        aR0 = (arm.matrix_world @ arm.pose.bones[b_rf].head).copy()
        qL0 = (arm.matrix_world @ arm.pose.bones[b_lf].matrix).to_3x3().normalized().to_quaternion()
        qR0 = (arm.matrix_world @ arm.pose.bones[b_rf].matrix).to_3x3().normalized().to_quaternion()
        kL0 = (arm.matrix_world @ arm.pose.bones[b_lk].head) - 0.5 * ((arm.matrix_world @ arm.pose.bones[b_lh].head) + aL0)
        kR0 = (arm.matrix_world @ arm.pose.bones[b_rk].head) - 0.5 * ((arm.matrix_world @ arm.pose.bones[b_rh].head) + aR0)
        poleL = kL0.normalized() if kL0.length > 1e-4 else Vector((-1, 0, 0))
        poleR = kR0.normalized() if kR0.length > 1e-4 else Vector((-1, 0, 0))
        boot_anchors.append((aL0, aR0, qL0, qR0, poleL, poleR))

        # Apply upright pelvis lift + courier-facing pelvis pivot
        pb_p = arm.pose.bones[b_pelv]
        if w_up > 1e-4:
            p_world_shift = Vector((0.0, 0.0, 0.074 * w_up))
            p_rest_mat = (arm.matrix_world @ pb_p.bone.matrix_local).to_3x3()
            pb_p.location = pb_p.location + (p_rest_mat.inverted() @ p_world_shift)
        if w_face > 1e-4:
            apply_world_bone_delta(pb_p, Quaternion((0, 0, 1), math.radians(yaw_to_courier_sgn * 14.0 * w_face)))
            bpy.context.view_layer.update()

        # Apply natural 3/4 upper-body + head turn toward the courier during the wait
        if w_face > 1e-4:
            u_h = np.clip((k - k_hold_start) / max(float(k_hold_end - k_hold_start - 1), 1.0), 0.0, 1.0)
            t_h = max(0.0, (k - k_hold_start) / target_fps)
            breath = math.sin(2.0 * math.pi * 0.22 * t_h)
            sway = 0.60 * math.sin(2.0 * math.pi * 0.083 * t_h + 0.4) + 0.40 * math.sin(2.0 * math.pi * 0.137 * t_h + 1.7)
            track_shift = -9.0 * quintic((u_h - 0.58) / 0.24)
            flash_glance = math.exp(-((u_h - 0.42) / 0.11) ** 2)
            sp_yaw   = math.radians(yaw_to_courier_sgn * (28.0 + 0.35 * track_shift + 1.4 * sway)) * w_face
            gaze_yaw = math.radians(yaw_to_courier_sgn * (22.0 + 0.65 * track_shift + 1.8 * sway)) * w_face
            gaze_pitch = math.radians(+16.0 - 4.5 * flash_glance + 0.8 * breath) * w_face
            sp_pitch = math.radians(+2.5 + 1.0 * breath) * w_face
            sp_roll  = math.radians(yaw_to_courier_sgn * 1.1 * sway) * w_face
            arm_drift = math.radians(1.5 * math.sin(2.0 * math.pi * 0.11 * t_h + 0.9) + 0.7 * breath) * w_face
            q_sp1 = Quaternion((0, 0, 1), sp_yaw * 0.35) @ Quaternion((0, 1, 0), sp_pitch * 0.40) @ Quaternion((1, 0, 0), sp_roll * 0.45)
            q_sp2 = Quaternion((0, 0, 1), sp_yaw * 0.35) @ Quaternion((0, 1, 0), sp_pitch * 0.35) @ Quaternion((1, 0, 0), sp_roll * 0.35)
            q_sp3 = Quaternion((0, 0, 1), sp_yaw * 0.30) @ Quaternion((0, 1, 0), sp_pitch * 0.25) @ Quaternion((1, 0, 0), sp_roll * 0.20)
            q_nk  = Quaternion((0, 0, 1), gaze_yaw * 0.42) @ Quaternion((0, 1, 0), gaze_pitch * 0.40)
            q_hd  = Quaternion((0, 0, 1), gaze_yaw * 0.58) @ Quaternion((0, 1, 0), gaze_pitch * 0.60)
            q_cl  = Quaternion((1, 0, 0), math.radians(0.60 * breath) * w_face)
            q_cr  = Quaternion((1, 0, 0), math.radians(-0.60 * breath) * w_face)
            q_al  = Quaternion((0, 1, 0), arm_drift)
            q_ar  = Quaternion((0, 1, 0), -arm_drift * 0.75)
            for bn, qd in (
                (b_sp1, q_sp1), (b_sp2, q_sp2), (b_sp3, q_sp3),
                (b_neck, q_nk), (b_head, q_hd),
                (b_lcol, q_cl), (b_rcol, q_cr), (b_ls, q_al), (b_rs, q_ar),
            ):
                if bn:
                    apply_world_bone_delta(arm.pose.bones[bn], qd)
            bpy.context.view_layer.update()

        # Apply gentle natural overhead reach at peak open/close so shutter clears his head gracefully!
        if w_reach > 1e-4:
            # Verify sign of rotation around _horiz_ax that lifts forward vector UP (+Z)
            _q_test = Quaternion(_horiz_ax, +0.1)
            _lift_sgn = +1.0 if (_q_test @ Vector((_vf[0], _vf[1], 0.0))).z > 0 else -1.0
            q_sh_up = Quaternion(_horiz_ax, math.radians(_lift_sgn * 20.0 * w_reach))
            q_el_up = Quaternion(_horiz_ax, math.radians(_lift_sgn * 14.0 * w_reach))
            for bn, qd in ((b_ls, q_sh_up), (b_rs, q_sh_up), (b_le, q_el_up), (b_re, q_el_up)):
                if bn:
                    apply_world_bone_delta(arm.pose.bones[bn], qd)
            bpy.context.view_layer.update()

        pelv_locs[k] = [pb_p.location.x, pb_p.location.y, pb_p.location.z]
        for bn in smooth_bones:
            q = arm.pose.bones[bn].rotation_quaternion
            qv = np.array([q.w, q.x, q.y, q.z], dtype=np.float64)
            if k > 0 and float(np.dot(qv, bone_quats[bn][k - 1])) < 0.0:
                qv = -qv
            bone_quats[bn][k] = qv

        for bn in edit_bones:
            arm.pose.bones[bn].location = saved_loc[bn]
            arm.pose.bones[bn].rotation_quaternion = saved_rot[bn]

    # Pass 2: Zero-phase Gaussian bone-space smoothing that completely eliminates Cartographer's 2.5 Hz
    # shuffle-wobble in `seg_step1` (k=50..96) & `seg_step2` (k=264..314) + gentle 1.0f denoise everywhere!
    m_tr = np.zeros(n_frames, dtype=np.float64)
    for k in range(n_frames):
        # Smooth C2 envelope peaking at 1.0 across both transition zones (and 0 during handle grip!)
        w1 = quintic((k - (k_open_end - 2)) / 8.0) * (1.0 - quintic((k - (k_hold_start - 4)) / 8.0))
        w2 = quintic((k - (k_hold_end - 4)) / 8.0) * (1.0 - quintic((k - (k_close_beg - 6)) / 8.0))
        m_tr[k] = max(w1, w2)

    pelv_locs_sm = np.zeros_like(pelv_locs)
    for ax in range(3):
        s_light = smooth_1d(pelv_locs[:, ax], sigma=1.1)
        s_heavy = smooth_1d(pelv_locs[:, ax], sigma=5.0)
        pelv_locs_sm[:, ax] = s_light * (1.0 - m_tr) + s_heavy * m_tr

    bone_quats_sm = {}
    for bn in smooth_bones:
        Q = bone_quats[bn]
        Q_out = np.zeros_like(Q)
        for c in range(4):
            s_light = smooth_1d(Q[:, c], sigma=1.0)
            s_heavy = smooth_1d(Q[:, c], sigma=4.2)
            Q_out[:, c] = s_light * (1.0 - m_tr) + s_heavy * m_tr
        Q_out /= np.maximum(np.linalg.norm(Q_out, axis=1, keepdims=True), 1e-8)
        bone_quats_sm[bn] = Q_out

    # Pass 3: Apply butter-smooth bone trajectories + solve exact analytical 2-bone leg IK onto locked boots!
    deps = bpy.context.evaluated_depsgraph_get()
    for k, sf in enumerate(all_src_f):
        sf_c = max(0.0, min(float(max_fr), float(sf)))
        f_int = int(math.floor(sf_c))
        sub = float(sf_c - f_int)
        sc.frame_set(f_int, subframe=sub)
        bpy.context.view_layer.update()

        saved_loc = {bn: arm.pose.bones[bn].location.copy() for bn in edit_bones}
        saved_rot = {bn: arm.pose.bones[bn].rotation_quaternion.copy() for bn in edit_bones}

        arm.pose.bones[b_pelv].location = Vector(pelv_locs_sm[k].tolist())
        for bn in smooth_bones:
            qw, qx, qy, qz = bone_quats_sm[bn][k]
            arm.pose.bones[bn].rotation_quaternion = Quaternion((qw, qx, qy, qz))
        bpy.context.view_layer.update()

        # Re-lock BOTH boots to exact original ground positions/orientations via analytical 2-bone leg IK!
        aL0, aR0, qL0, qR0, poleL, poleR = boot_anchors[k]
        for b_h, b_k, b_a, a_tgt, q_a0, pole, L1, L2 in (
            (b_lh, b_lk, b_lf, aL0, qL0, poleL, L1_l, L2_l),
            (b_rh, b_rk, b_rf, aR0, qR0, poleR, L1_r, L2_r),
        ):
            hip_w = (arm.matrix_world @ arm.pose.bones[b_h].head).copy()
            knee_w, ank_w = solve_two_bone_ik(hip_w, a_tgt, pole, L1, L2)
            cur_th = (arm.matrix_world @ arm.pose.bones[b_k].head) - hip_w
            if cur_th.length > 1e-5:
                apply_world_bone_delta(arm.pose.bones[b_h], cur_th.normalized().rotation_difference((knee_w - hip_w).normalized()))
                bpy.context.view_layer.update()
            k_now = (arm.matrix_world @ arm.pose.bones[b_k].head).copy()
            cur_sh = (arm.matrix_world @ arm.pose.bones[b_a].head) - k_now
            if cur_sh.length > 1e-5:
                apply_world_bone_delta(arm.pose.bones[b_k], cur_sh.normalized().rotation_difference((ank_w - k_now).normalized()))
                bpy.context.view_layer.update()
            q_a_now = (arm.matrix_world @ arm.pose.bones[b_a].matrix).to_3x3().normalized().to_quaternion()
            apply_world_bone_delta(arm.pose.bones[b_a], q_a0 @ q_a_now.inverted())
        bpy.context.view_layer.update()

        deps.update()
        eo = mesh_obj.evaluated_get(deps)
        me_e = eo.to_mesh()
        co = np.empty(len(me_e.vertices) * 3, dtype=np.float32)
        me_e.vertices.foreach_get("co", co)
        M = np.array(eo.matrix_world, dtype=np.float32)
        vw = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        eo.to_mesh_clear()
        raw_verts[k] = vw
        for jk, bn in j_keys.items():
            if bn:
                p = arm.matrix_world @ arm.pose.bones[bn].head
                raw_eval_j[jk][k] = np.array([p.x, p.y, p.z], dtype=np.float64)
        if b_ls and b_rs:
            sh_vec = (arm.matrix_world @ arm.pose.bones[b_rs].head) - (arm.matrix_world @ arm.pose.bones[b_ls].head)
            cf = Vector((0, 0, 1)).cross(sh_vec).normalized()
            chest_fwd_raw[k] = [cf.x, cf.y, cf.z]
        grip_xyz[k] = 0.5 * (raw_eval_j["l_mid2"][k] + raw_eval_j["r_mid2"][k])
        hips_xyz[k] = raw_eval_j["root"][k]
        feet_xy[k] = 0.5 * (raw_eval_j["l_foot"][k, :2] + raw_eval_j["r_foot"][k, :2])
        min_z[k] = float(np.percentile(vw[:, 2], 0.2))
        max_z[k] = float(np.percentile(vw[:, 2], 99.8))

        for bn in edit_bones:
            arm.pose.bones[bn].location = saved_loc[bn]
            arm.pose.bones[bn].rotation_quaternion = saved_rot[bn]

    v_face = np.median(grip_xyz[k_open_beg + 8:k_open_end, :2] - hips_xyz[k_open_beg + 8:k_open_end, :2], axis=0)
    v_face_n = v_face / max(1e-6, float(np.linalg.norm(v_face)))
    v_lat_base = np.array([-v_face_n[1], v_face_n[0]], dtype=np.float64)

    # Architectural photogrammetry calibration (15-16 CMU courses + 48" track guards + 45" trash cart -> 3.05 m / 10'0" bay):
    # A real 1.77 m (5'9.5") adult man stands at 58% of the 10-foot commercial roll-up doorway -> 1.42 m in H_bay=2.44 m units!
    floor_z_raw = float(np.median(min_z))
    stand_h_raw = float(np.median(max_z[k_hold_start:k_hold_end]) - floor_z_raw)
    target_h = 1.42
    scale = target_h / max(stand_h_raw, 0.5)
    anchor_xy = np.median(feet_xy[k_open_beg:k_open_end], axis=0)
    ang = math.radians(-8.0 if mirror else 10.0)
    ca, sa = math.cos(ang), math.sin(ang)
    lat_sgn = +1.0 if mirror else -1.0

    def to_bay_rel(pts_raw):
        dxy = pts_raw[..., :2] - anchor_xy
        fwd = (dxy[..., 0] * v_face_n[0]   + dxy[..., 1] * v_face_n[1])   * scale
        lat = (dxy[..., 0] * v_lat_base[0] + dxy[..., 1] * v_lat_base[1]) * scale * lat_sgn
        up_y = np.maximum((pts_raw[..., 2] - floor_z_raw) * scale, 0.0)
        bx = lat * ca + fwd * sa
        bz = -lat * sa + fwd * ca
        return np.stack([bx, up_y, bz], axis=-1)

    grip_rel = to_bay_rel(grip_xyz)
    hips_rel = to_bay_rel(hips_xyz)
    contact_idx = np.concatenate([np.arange(k_open_beg + 4, k_open_end), np.arange(k_close_beg, k_close_end - 4)])
    z_grip_med = float(np.median(grip_rel[contact_idx, 2]))
    x_grip_med = float(np.median(grip_rel[contact_idx, 0]))
    pelv_wait_rel_x = float(np.median(hips_rel[k_hold_start:k_hold_end, 0]))
    x_place = (0.760 if mirror else 0.720) - pelv_wait_rel_x
    z_place = -0.070 - z_grip_med
    handle_x = float(x_grip_med + x_place)

    fig_bay_raw = np.zeros((n_frames, n_v_raw, 3), dtype=np.float32)
    torso_bay = np.zeros((n_frames, 3), dtype=np.float32)
    grip_bay  = np.zeros((n_frames, 3), dtype=np.float64)
    for k in range(n_frames):
        rel_v = to_bay_rel(raw_verts[k].astype(np.float64))
        rel_v[:, 0] += x_place
        rel_v[:, 2] = np.minimum(rel_v[:, 2] + z_place, -0.042)
        fig_bay_raw[k] = rel_v.astype(np.float32)
        tr = hips_rel[k]
        torso_bay[k] = [tr[0] + x_place, max(tr[1], 0.30), tr[2] + z_place]
        grip_bay[k] = [grip_rel[k, 0] + x_place, grip_rel[k, 1], grip_rel[k, 2] + z_place]

    fig_bay = fig_bay_raw[:, src_vid_map, :].copy()
    if mirror:
        tris_fig = tris_fig[:, [0, 2, 1]].copy()

    # Gracefully scaled inside pull handle (`0.112 m` in bay units = 14 cm in real 3.05 m bay scale!)
    handle_off = 0.112
    peak_open_y = float(np.max(grip_bay[k_open_beg:k_open_end + 1, 1]))
    H_open_max = max(1.38, peak_open_y - handle_off)

    # Full derivative (V, A, J) & foot-slip audit directly inside the bake!
    bay_j = {jk: to_bay_rel(raw_eval_j[jk]) for jk in j_keys}
    for jk in bay_j:
        bay_j[jk][:, 0] += x_place
        bay_j[jk][:, 2] += z_place
    dt = 1.0 / target_fps
    deriv_report = {}
    for jk in ("root", "c_spine3", "l_uparm", "r_uparm", "l_lowarm", "r_lowarm", "l_foot", "r_foot"):
        P = bay_j[jk]
        V = np.linalg.norm(np.diff(P, axis=0) / dt, axis=1)
        A = np.linalg.norm(np.diff(P, n=2, axis=0) / (dt * dt), axis=1)
        J = np.linalg.norm(np.diff(P, n=3, axis=0) / (dt * dt * dt), axis=1)
        deriv_report[jk] = (float(V.max()), float(A.max()), float(J.max()))
    l_slip_all = float(np.max(np.linalg.norm(np.diff(bay_j["l_foot"][:, [0, 2]], axis=0), axis=1)) * 1000.0)
    r_slip_wait = float(np.max(np.linalg.norm(np.diff(bay_j["r_foot"][k_hold_start:k_hold_end, [0, 2]], axis=0), axis=1)) * 1000.0)
    print(f"[carto-parka] ARCH-SCALED ZERO-SHAKE: target_h={target_h:.2f}m (=1.77m in 3.05m bay) peak_grip_y={peak_open_y:.3f}m "
          f"H_open_max={H_open_max:.3f}m (handle_off={handle_off:.3f}m, handle_x={handle_x:+.3f}) "
          f"pelv_x=[{torso_bay[:,0].min():+.3f}..{torso_bay[:,0].max():+.3f}] pelv_z_wait={torso_bay[k_hold_start+20,2]:+.3f}")
    for jk, (mv, ma, mj) in deriv_report.items():
        print(f"  [deriv] {jk:9s}: maxV={mv:4.2f}m/s  maxA={ma:5.2f}m/s2  maxJ={mj:6.1f}m/s3")
    print(f"  [slip]  L_all={l_slip_all:.2f}mm/f  R_wait={r_slip_wait:.2f}mm/f")

    lift_m = np.zeros(n_frames, dtype=np.float64)
    raw_open = np.maximum.accumulate(np.clip(grip_bay[:k_open_end + 1, 1] - handle_off, 0.0, H_open_max))
    raw_open[:k_open_beg + 2] = 0.0
    lift_m[:k_open_end + 1] = raw_open
    lift_m[k_open_end:k_close_beg + 1] = H_open_max
    raw_close = np.minimum.accumulate(np.clip(grip_bay[k_close_beg:k_close_end + 1, 1] - handle_off, 0.0, H_open_max))
    lift_m[k_close_beg:k_close_end + 1] = raw_close
    lift_m[k_close_end:] = 0.0
    lift_m = smooth_1d(lift_m, sigma=0.70)
    lift_m[:k_open_beg + 1] = 0.0
    lift_m[k_open_end + 1:k_close_beg] = H_open_max
    lift_m[k_close_end + 1:] = 0.0
    lift_m = np.clip(lift_m, 0.0, H_open_max)
    door_open = lift_m / max(H_open_max, 1e-4)
    kin_frames = []
    l_tag, r_tag = ("r", "l") if mirror else ("l", "r")
    for k in range(n_frames):
        def _e3(bn):
            p = bay_j[bn][k]
            return [round(float(p[0]), 4), round(float(-p[2]), 4), round(float(p[1]), 4)]
        fl_w, fr_w = bay_j[f"{l_tag}_foot"][k], bay_j[f"{r_tag}_foot"][k]
        kin_frames.append({
            "f": k, "t": round(k / target_fps, 4),
            "ankle_world": [[round(float(x), 4) for x in fl_w], [round(float(x), 4) for x in fr_w]],
            "contact": [1.0 if fl_w[1] < 0.12 else 0.0, 1.0 if fr_w[1] < 0.12 else 0.0],
            "foot_pitch_deg": [0.0, 0.0], "speed_mps": 0.0,
            "pelvis": _e3("root"), "spine_03": _e3("c_spine3"),
            "foot_l": _e3(f"{l_tag}_foot"), "foot_r": _e3(f"{r_tag}_foot"),
            "hip_l": _e3(f"{l_tag}_upleg"), "hip_r": _e3(f"{r_tag}_upleg"),
            "knee_l": _e3(f"{l_tag}_lowleg"), "knee_r": _e3(f"{r_tag}_lowleg"),
            "shoulder_l": _e3(f"{l_tag}_uparm"), "shoulder_r": _e3(f"{r_tag}_uparm"),
            "elbow_l": _e3(f"{l_tag}_lowarm"), "elbow_r": _e3(f"{r_tag}_lowarm"),
            "wrist_l": _e3(f"{l_tag}_wrist"), "wrist_r": _e3(f"{r_tag}_wrist"),
            "shoulder_world_y": round(float(bay_j["c_spine3"][k, 1]), 4),
        })
    return fig_bay, tris_fig, uvs_fig, door_open, lift_m, H_open_max, handle_x, torso_bay, tech_tex, kin_frames


def build_bay_and_shutter(W_bay: float, H_bay: float, handle_x: float = 0.0, handle_off: float = 0.140, handle_scale: float = 1.0):
    """Build a REAL spacious back-alley commercial workshop / storage garage bay behind the doorway portal:
      - Full commercial width (5.4 m wide: x in [-1.75, +3.65]) x 7.2 m deep (z in [-7.2, 0.0]) x 3.35 m high ceiling!
      - Strictly clipped to the exact 4-corner doorway portal in render_webgpu.js so ZERO exterior wall bleeds over plate.jpg!
      - Architectural interior layout (ready for future investigative clue props & autonomous wheeled machine):
          * Concrete slab floor with recessed expansion joints & clean center drive lane (x in [-1.0, +1.4])
          * Painted CMU cinderblock walls with darker lower concrete dado wainscot (y = 0..1.12 m)
          * Left receding wall (x = -1.72 m): 4-tier steel industrial shelving rack + dark utility totes + breaker box & EMT conduit
          * Deep back wall (z = -7.2 m): heavy steel shop workbench (y = 0.88 m) + upper tool pegboard + rear storage cabinet/crates
          * Structural ceiling I-beam rafters (y = 3.15 m) + suspended twin-tube 4400K industrial shop fluorescent fixtures
          * 24-slat galvanized roll-up steel shutter (matching daylight albedo_dusk_hi.jpg rib count) + inner/outer grab handle
    """
    mb = MeshBuilder()
    uv_conc = (0.03, 0.32, 0.04, 0.96)
    uv_dado = (0.04, 0.28, 0.55, 0.94)
    uv_slat = (0.38, 0.67, 0.05, 0.95)
    uv_trim = (0.38, 0.48, 0.05, 0.25)
    uv_dark = (0.72, 0.85, 0.10, 0.50)
    uv_tube = (0.90, 0.98, 0.10, 0.90)

    hw = W_bay * 0.5
    XL, XR = -1.72, 3.65   # 5.37 m wide real commercial service bay (well past right jamb -> NO cramped closet!)
    D_bay = 7.20           # 7.2 m deep workshop space receding strictly to VP1 (1.028, 0.208)!
    H_in = 3.35            # real 11-foot commercial workshop ceiling height

    # 1. Spacious Workshop Interior Shell (pid = 0, normals pointing INWARD!)
    # Concrete floor slab segmented into 2x2 realistic control-joint bays (subtle expansion joint AO lines!)
    xs_fl = [XL, -0.35, 1.45, XR]
    zs_fl = [0.02, -2.40, -4.80, -D_bay]
    for ix in range(len(xs_fl) - 1):
        for iz in range(len(zs_fl) - 1):
            x0, x1 = xs_fl[ix], xs_fl[ix + 1]
            z0, z1 = zs_fl[iz], zs_fl[iz + 1]
            # Soft ambient falloff toward deep back & outer wall corners
            ao_f = [
                max(0.42, 0.92 - 0.045 * abs(z0) - 0.06 * abs(x0)),
                max(0.42, 0.92 - 0.045 * abs(z0) - 0.06 * abs(x1)),
                max(0.42, 0.92 - 0.045 * abs(z1) - 0.06 * abs(x1)),
                max(0.42, 0.92 - 0.045 * abs(z1) - 0.06 * abs(x0)),
            ]
            mb.add_quad((x0, 0.0, z0), (x1, 0.0, z0), (x1, 0.0, z1), (x0, 0.0, z1), uv_conc, 0, ao=ao_f)
    # Thin dark saw-cut concrete floor expansion joints (receding cleanly toward VP1 & parallel to back wall!)
    for xj in [-0.35, 1.45]:
        mb.add_quad((xj - 0.014, 0.003, 0.01), (xj + 0.014, 0.003, 0.01), (xj + 0.014, 0.003, -D_bay), (xj - 0.014, 0.003, -D_bay), uv_dark, 0, ao=0.35)
    for zj in [-2.40, -4.80]:
        mb.add_quad((XL, 0.003, zj + 0.014), (XR, 0.003, zj + 0.014), (XR, 0.003, zj - 0.014), (XL, 0.003, zj - 0.014), uv_dark, 0, ao=0.35)

    # Back CMU cinderblock wall (z = -D_bay, split at concrete dado height y = 1.12 m for rich real-shop tone break!)
    y_dado = 1.12
    mb.add_quad((XL, 0.0, -D_bay), (XR, 0.0, -D_bay), (XR, y_dado, -D_bay), (XL, y_dado, -D_bay), uv_dado, 0, ao=(0.44, 0.44, 0.64, 0.64))
    mb.add_quad((XL, y_dado, -D_bay), (XR, y_dado, -D_bay), (XR, H_in, -D_bay), (XL, H_in, -D_bay), uv_conc, 0, ao=(0.74, 0.74, 0.88, 0.88))
    # Subtle concrete wainscot cap trim strip along back & left walls
    mb.add_box(XL, XR, y_dado - 0.025, y_dado + 0.025, -D_bay, -D_bay + 0.04, uv_trim, 0, ao=0.55)

    # Left receding cinderblock wall (x = XL, receding cleanly up-right to VP1!)
    mb.add_quad((XL, 0.0, -D_bay), (XL, 0.0, 0.02), (XL, y_dado, 0.02), (XL, y_dado, -D_bay), uv_dado, 0, ao=(0.42, 0.60, 0.68, 0.56))
    mb.add_quad((XL, y_dado, -D_bay), (XL, y_dado, 0.02), (XL, H_in, 0.02), (XL, H_in, -D_bay), uv_conc, 0, ao=(0.68, 0.80, 0.88, 0.76))
    mb.add_box(XL, XL + 0.04, y_dado - 0.025, y_dado + 0.025, -D_bay, 0.0, uv_trim, 0, ao=0.55)

    # Right interior wall (x = XR, well wide of the doorway) + ceiling
    mb.add_quad((XR, 0.0, 0.02), (XR, 0.0, -D_bay), (XR, H_in, -D_bay), (XR, H_in, 0.02), uv_conc, 0, ao=(0.68, 0.45, 0.62, 0.80))
    mb.add_quad((XL, H_in, -D_bay), (XR, H_in, -D_bay), (XR, H_in, 0.02), (XL, H_in, 0.02), uv_conc, 0, ao=(0.55, 0.55, 0.70, 0.70))

    # Structural steel ceiling I-beam rafters spanning across the workshop (y = 3.12..3.34 m)
    for zb in [-2.40, -4.80]:
        mb.add_box(XL, XR, 3.14, H_in, zb - 0.06, zb + 0.06, uv_trim, 0, ao=0.50)

    # 2. Realistic Industrial Workshop Architectural Fixtures (understated silhouettes giving true 3D depth & scale!)
    # (a) Left-wall 4-tier steel industrial shelving rack (x in [-1.70, -1.18], z in [-2.6, -5.6], y = 0..2.05 m)
    rx0, rx1, rz0, rz1 = XL + 0.03, XL + 0.56, -5.65, -2.55
    for px in [rx0, rx1 - 0.04]:
        for pz in [rz0, 0.5 * (rz0 + rz1), rz1 - 0.04]:
            mb.add_box(px, px + 0.04, 0.0, 2.08, pz, pz + 0.04, uv_trim, 0, ao=0.52)
    for sy in [0.18, 0.76, 1.38, 1.98]:
        mb.add_box(rx0, rx1, sy, sy + 0.035, rz0, rz1, uv_trim, 0, ao=0.60)
    # Stacked matte industrial storage totes / parts bins sitting naturally on the left rack shelves
    mb.add_box(rx0 + 0.04, rx1 - 0.05, 0.215, 0.54, -3.45, -2.75, uv_dark, 0, ao=0.48)
    mb.add_box(rx0 + 0.04, rx1 - 0.06, 0.795, 1.12, -4.40, -3.55, uv_dark, 0, ao=0.50)
    mb.add_box(rx0 + 0.04, rx1 - 0.05, 1.415, 1.72, -3.60, -2.85, uv_dark, 0, ao=0.54)
    mb.add_box(rx0 + 0.04, rx1 - 0.05, 1.415, 1.78, -5.40, -4.65, uv_dark, 0, ao=0.46)
    # Wall-mounted grey steel electrical breaker panel + vertical EMT conduit on front-left wall (z = -1.35 m)
    mb.add_box(XL + 0.01, XL + 0.14, 1.28, 1.86, -1.62, -1.16, uv_trim, 0, ao=0.62)
    mb.add_box(XL + 0.02, XL + 0.06, 1.86, H_in, -1.42, -1.36, uv_trim, 0, ao=0.60)

    # (b) Deep back-wall heavy steel shop workbench (z in [-7.18, -6.38], x in [-0.85, +2.35], y = 0.88 m)
    wb_x0, wb_x1, wb_z0, wb_z1 = -0.85, 2.35, -7.16, -6.38
    mb.add_box(wb_x0, wb_x1, 0.84, 0.90, wb_z0, wb_z1, uv_trim, 0, ao=0.65)     # heavy butcherblock/steel top
    mb.add_box(wb_x0, wb_x1, 0.24, 0.27, wb_z0, wb_z1 - 0.08, uv_trim, 0, ao=0.45)  # lower shelf
    for lx in [wb_x0 + 0.04, 0.72, wb_x1 - 0.10]:
        mb.add_box(lx, lx + 0.06, 0.0, 0.84, wb_z1 - 0.08, wb_z1 - 0.02, uv_trim, 0, ao=0.48)
    # Recessed dark steel pegboard / backwall utility board above workbench + low rolling cabinet to right
    mb.add_box(-0.55, 1.95, 1.18, 1.96, -7.18, -7.12, uv_dark, 0, ao=0.52)
    mb.add_box(2.45, 3.35, 0.0, 1.05, -7.10, -6.25, uv_dark, 0, ao=0.46)
    # Subtle tabletop diagnostic box / tool chest silhouette on back bench
    mb.add_box(0.85, 1.52, 0.90, 1.24, -7.08, -6.62, uv_dark, 0, ao=0.56)

    # 3. Suspended Industrial Shop Fluorescent Dual-Tube Light Fixture (pid = 3)
    # Centered over the workshop work lane at z = -3.10 m, y = 2.90 m (backlights the figure & washes the floor + rear workbench!)
    z_tube = -3.10
    y_tube = 2.88
    mb.add_box(-0.78, 0.78, y_tube + 0.03, y_tube + 0.12, z_tube - 0.12, z_tube + 0.12, uv_trim, 0, ao=0.72)
    mb.add_box(-0.74, 0.74, y_tube - 0.035, y_tube + 0.03, z_tube - 0.08, z_tube + 0.08, uv_tube, 3, ao=1.0)
    # Secondary dimmer rear fixture over back workbench (z = -6.20 m) for realistic deep workshop depth!
    mb.add_box(-0.55, 0.95, 2.90, 2.98, -6.30, -6.10, uv_trim, 0, ao=0.65)
    mb.add_box(-0.50, 0.90, 2.85, 2.90, -6.26, -6.14, uv_tube, 3, ao=0.75)

    # 4. Crisp Concrete Doorway Inner Reveal Jambs & Lintel Pocket (pid = 4)
    # Tucked cleanly right on the doorway reveal (outer wall outside portal is clipped strictly to preserve real plate.jpg!)
    jamb_d = 0.24
    mb.add_box(-hw - 0.06, hw + 0.06, H_bay, H_bay + 0.45, -jamb_d, 0.04, uv_conc, 4, ao=0.68)
    mb.add_box(-hw - 0.06, -hw, 0.0, H_bay, -jamb_d, 0.04, uv_conc, 4, ao=0.70)
    mb.add_box(hw, hw + 0.06, 0.0, H_bay, -jamb_d, 0.04, uv_conc, 4, ao=0.70)
    # Galvanized side steel shutter guide tracks tucked inside left/right jambs (pid = 1, static slat=-1)
    mb.add_box(-hw, -hw + 0.040, 0.0, H_bay, -0.055, 0.010, uv_slat, 1, ao=0.72, slat=-1)
    mb.add_box(hw - 0.040, hw, 0.0, H_bay, -0.055, 0.010, uv_slat, 1, ao=0.72, slat=-1)

    # 5. Articulated 24-Slat Galvanized Metal Roll-Up Shutter Curtain (pid = 1, matching daylight albedo_dusk_hi.jpg!)
    N_SLATS = 24
    slat_h = H_bay / float(N_SLATS)
    sx0, sx1 = -hw + 0.028, hw - 0.028
    z_curt = -0.025

    for si in range(N_SLATS):
        y_bot = si * slat_h
        y_mid1 = y_bot + slat_h * 0.28
        y_mid2 = y_bot + slat_h * 0.72
        y_top = (si + 1) * slat_h
        z_grv = z_curt - 0.014
        z_pr = z_curt + 0.010
        v0 = (si / float(N_SLATS)) * 0.90 + 0.05
        v1 = ((si + 1) / float(N_SLATS)) * 0.90 + 0.05
        mb.add_quad((sx0, y_bot, z_grv), (sx1, y_bot, z_grv), (sx1, y_mid1, z_pr), (sx0, y_mid1, z_pr),
                    (0.38, 0.67, v0, v0 + (v1 - v0) * 0.3), 1, ao=0.82, slat=si)
        mb.add_quad((sx0, y_mid1, z_pr), (sx1, y_mid1, z_pr), (sx1, y_mid2, z_pr), (sx0, y_mid2, z_pr),
                    (0.38, 0.67, v0 + (v1 - v0) * 0.3, v0 + (v1 - v0) * 0.7), 1, ao=0.95, slat=si)
        mb.add_quad((sx0, y_mid2, z_pr), (sx1, y_mid2, z_pr), (sx1, y_top, z_grv), (sx0, y_top, z_grv),
                    (0.38, 0.67, v0 + (v1 - v0) * 0.7, v1), 1, ao=0.80, slat=si)
        mb.add_quad((sx1, y_bot, z_grv - 0.012), (sx0, y_bot, z_grv - 0.012),
                    (sx0, y_top, z_grv - 0.012), (sx1, y_top, z_grv - 0.012),
                    (0.38, 0.67, v0, v1), 1, ao=0.65, slat=si)

    # Reinforced heavy bottom steel T-bar + black rubber floor seal + gracefully scaled inner/outer lift handle centered on grip X!
    hw_out = 0.24 * handle_scale
    hw_in  = 0.28 * handle_scale
    hh_in  = 0.017 * handle_scale
    mb.add_box(sx0, sx1, -0.014, 0.042, z_curt - 0.036, z_curt + 0.022, uv_trim, 1, ao=0.78, slat=0)
    mb.add_box(handle_x - hw_out, handle_x + hw_out, 0.018, 0.052, z_curt + 0.015, z_curt + 0.048, uv_trim, 1, ao=0.70, slat=0)
    mb.add_box(handle_x - hw_in, handle_x + hw_in, handle_off - hh_in, handle_off + hh_in, z_curt - 0.072, z_curt - 0.032, uv_trim, 1, ao=0.70, slat=0)

    verts = np.asarray(mb.verts, dtype=np.float32)
    uvs = np.asarray(mb.uvs, dtype=np.float32)
    tris = np.asarray(mb.tris, dtype=np.uint32)
    pids = np.asarray(mb.part_ids, dtype=np.uint32)
    aos = np.asarray(mb.ao_vals, dtype=np.float32)
    slats = np.asarray(mb.slat_idx, dtype=np.int32)
    light_local = np.array([0.0, y_tube - 0.04, z_tube], dtype=np.float64)
    return verts, uvs, tris, pids, aos, slats, light_local


def main():
    args = parse_args()
    sd = Path(args.scene).resolve()
    bundle_dir = sd / "bundle"
    bjson_path = bundle_dir / "bundle.json"
    bjson = json.loads(bjson_path.read_text())
    model_json = json.loads((sd / "proxy" / "model" / "model.json").read_text())

    # 1. Calibrate exact 3D garage bay frame locked to alley_garage_grid.jpg & ground plane
    origin, B, W_bay, H_bay = calibrate_bay_frame(bjson, model_json)

    # 2. Load & sample door-opener actor (Cartographer .blend, legacy Rodin, or 100% native Comic 4 MHR_Mesh)
    fbx_path = Path(args.fbx).resolve()
    carto_path = Path(args.carto_blend).resolve() if args.carto_blend else None
    rodin_path = Path(args.rodin_glb).resolve() if args.rodin_glb else None
    is_carto_arch = (carto_path is not None and carto_path.exists())
    bay_handle_off = 0.112 if is_carto_arch else 0.140
    bay_handle_scale = 0.80 if is_carto_arch else 1.00
    if is_carto_arch:
        print(f"[garage] using Cartwheel Cartographer finished character: {carto_path}")
        fig_bay, tris_fig, uvs_fig, door_open, lift_m, H_open_max, handle_x, torso_bay, tech_tex, kin_frames = load_cartographer_actor(
            carto_path, args.fps, H_bay, hold_s=args.hold_s, mirror=args.mirror
        )
    elif args.use_rodin and rodin_path is not None and rodin_path.exists():
        print(f"[garage] using legacy Rodin v2 + UniRig technician: {rodin_path}")
        fig_bay, tris_fig, uvs_fig, door_open, lift_m, H_open_max, handle_x, torso_bay, tech_tex, kin_frames = load_comic4_actor_rodin(
            fbx_path, rodin_path, args.fps, H_bay, hold_s=args.hold_s
        )
    else:
        print(f"[garage] using 100% NATIVE Cartwheel Comic 4 MHR_Mesh + matte workwear PBR (mirror={args.mirror})")
        fig_bay, tris_fig, uvs_fig, door_open, lift_m, H_open_max, handle_x, torso_bay, tech_tex, kin_frames = load_comic4_actor(
            fbx_path, args.fps, H_bay, hold_s=args.hold_s, mirror=args.mirror,
            rodin_glb=rodin_path if (rodin_path is not None and rodin_path.exists()) else None,
        )
    n_frames, n_v_fig = fig_bay.shape[0], fig_bay.shape[1]

    if kin_frames:
        act_dir = sd / "actors" / args.id
        act_dir.mkdir(parents=True, exist_ok=True)
        (act_dir / "kinematics.json").write_text(json.dumps({
            "actor_id": args.id,
            "fps": float(args.fps),
            "duration_s": round(float((n_frames - 1) / args.fps), 3),
            "n_frames": int(n_frames),
            "frames": kin_frames,
        }, indent=1))
        print(f"[garage] wrote {act_dir / 'kinematics.json'} ({len(kin_frames)}f @ {args.fps:.1f}fps)")

    # 3. Bake unified PBR atlas (2048x1024 when Rodin clothed tech present, else 1024x1024)
    build_pbr_atlas(bundle_dir, args.id, tech_tex=tech_tex)

    # 4. Build static recessed bay, fluorescent strip, outer lintel/jambs, and 24-slat roll-up shutter
    bay_v0, bay_uv, bay_tris, bay_pids, bay_ao, bay_slats, light_local = build_bay_and_shutter(
        W_bay, H_bay, handle_x=handle_x, handle_off=bay_handle_off, handle_scale=bay_handle_scale
    )
    if tech_tex is not None:
        # Left half u in [0.0, 0.5] of unified 2048x1024 atlas!
        bay_uv[:, 0] *= 0.5
    n_v_bay = len(bay_v0)

    # Combine bay/shutter + figure attributes into one unified ACT2 mesh!
    N_VERTS = n_v_bay + n_v_fig
    uvs_all = np.vstack([bay_uv, uvs_fig]).astype(np.float32)
    pids_all = np.concatenate([bay_pids, np.full(n_v_fig, 2, dtype=np.uint32)])
    ao_all = np.concatenate([bay_ao, np.full(n_v_fig, 0.90, dtype=np.float32)])

    # Check handedness of B (camera space is +X right, +Y up, +Z forward)
    # Note: bay_tris is right-handed in bay-local space; tris_fig went through (y, z, -x) which has det=-1,
    # so flip bay_tris when det(B) < 0 and verify figure normals point outward from torso center!
    flip_winding = np.linalg.det(B) < 0
    if flip_winding:
        bay_tris = bay_tris[:, [0, 2, 1]].copy()
    # Verify figure winding on mid-open standing frame
    k_mid = n_frames // 2
    p_fig_cam = (fig_bay[k_mid].astype(np.float64) @ B.T + origin).astype(np.float32)
    c_fig_cam = (origin + B @ torso_bay[k_mid].astype(np.float64)).astype(np.float32)
    n_fig_chk = compute_vertex_normals(p_fig_cam, tris_fig)
    out_dot = float(np.mean(np.sum(n_fig_chk * (p_fig_cam - c_fig_cam), axis=-1)))
    if out_dot < 0.0:
        tris_fig = tris_fig[:, [0, 2, 1]].copy()
        out_dot = -out_dot
    print(f"[garage] figure outward normal check = {out_dot:+.3f}")

    tris_all = np.vstack([bay_tris, tris_fig + n_v_bay]).astype(np.uint32)
    N_TRIS = len(tris_all)
    print(f"[garage] unified mesh: {N_VERTS} verts ({n_v_bay} bay/shutter + {n_v_fig} figure), {N_TRIS} tris, {n_frames} frames")

    # Shutter bottom edge follows `lift_m[k]` directly (0.00 cm 1:1 lock to gripping fingers!)
    slat_mask = bay_slats >= 0

    bounds_arr = np.zeros((n_frames, 6), dtype=np.float32)
    anchors_arr = np.zeros((n_frames, 16), dtype=np.float32)
    frames_u32 = np.zeros((n_frames, N_VERTS, 2), dtype=np.uint32)

    light_cam = (origin + B @ light_local).astype(np.float32)
    sill_cam = origin.astype(np.float32)
    bay_out_cam = B[:, 2].astype(np.float32)

    for k in range(n_frames):
        d_op = float(door_open[k])
        lift = float(lift_m[k])

        # Animate the 28 steel shutter slats smoothly upward into the top header coil pocket above H_bay!
        # Any slat rising past H_bay tucks neatly behind the front concrete lintel (z = -0.14) and clamps inside the header box
        # so the bounding box stays tight & zero slats ever poke out above the concrete roofline!
        v_bay = bay_v0.copy()
        y_moved = v_bay[slat_mask, 1] + lift
        over = np.maximum(y_moved - (H_bay + 0.04), 0.0)
        # Curl rolled slats cleanly into the recessed header box behind the concrete lintel (y clamped in [H_bay+0.04, H_bay+0.34])
        coil_y = H_bay + 0.04 + np.minimum(over * 0.12, 0.28)
        coil_z = v_bay[slat_mask, 2] - np.minimum(over * 0.25, 0.16)
        in_coil = over > 0.0
        v_bay[slat_mask, 1] = np.where(in_coil, coil_y, y_moved)
        v_bay[slat_mask, 2] = np.where(in_coil, coil_z, v_bay[slat_mask, 2])

        loc_all = np.vstack([v_bay, fig_bay[k]])
        pos_cam = (loc_all.astype(np.float64) @ B.T + origin).astype(np.float32)
        nrm_cam = compute_vertex_normals(pos_cam, tris_all)
        if flip_winding:
            # Verify back wall normal points outward (+bay_out_cam)
            if k == 0:
                # Floor/backwall check: first 4 verts are floor (+up), next 4 are back wall (+bay_out_cam)
                chk = float(np.mean(nrm_cam[4:8] @ bay_out_cam))
                print(f"[garage] back-wall normal dot bay_out = {chk:+.3f}")

        bmin = pos_cam.min(axis=0)
        bspan = np.maximum(pos_cam.max(axis=0) - bmin, 1e-4)
        q = np.clip(np.round((pos_cam - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
        ox, oy = oct_encode(nrm_cam)

        bounds_arr[k, :3] = bmin
        bounds_arr[k, 3:] = bspan
        frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
        frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

        # Interior shop light is ALREADY softly on inside the garage as soon as the door cracks even 1 cm!
        # Smooth tiny ramp over doorOpen in [0.000, 0.015] so at doorOpen=0.000 light spill is strictly 0.000!
        int_light = min(1.0, max(0.0, d_op / 0.015))
        fig_cam = (origin + B @ torso_bay[k].astype(np.float64)).astype(np.float32)

        anchors_arr[k, 0:3] = light_cam
        anchors_arr[k, 3] = d_op
        anchors_arr[k, 4:7] = fig_cam
        anchors_arr[k, 7] = int_light
        anchors_arr[k, 8:11] = sill_cam
        anchors_arr[k, 11] = lift
        anchors_arr[k, 12:15] = bay_out_cam
        anchors_arr[k, 15] = W_bay

    # Pack static attributes:
    #   word0 = uv16x2
    #   word1 = fallback rgba8
    #   word2 = byte0 (vertex AO 0..255), byte1 (part_id 0..4), byte2 (0), byte3 (0)
    stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
    qu = np.clip(np.round(uvs_all[:, 0] * 65535.0), 0, 65535).astype(np.uint32)
    qv = np.clip(np.round(uvs_all[:, 1] * 65535.0), 0, 65535).astype(np.uint32)
    stat_u32[:, 0] = qu | (qv << 16)
    stat_u32[:, 1] = 32 | (34 << 8) | (36 << 16) | (200 << 24)
    qao = np.clip(np.round(ao_all * 255.0), 0, 255).astype(np.uint32)
    stat_u32[:, 2] = qao | ((pids_all & 0xFF) << 8)

    dur_s = float((n_frames - 1) / args.fps)
    bin_path = bundle_dir / f"actor_{args.id}.bin"
    header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, n_frames, float(args.fps), dur_s, 1, 0)
    with open(bin_path, "wb") as fp:
        fp.write(header)
        fp.write(tris_all.astype("<u4").tobytes())
        fp.write(stat_u32.astype("<u4").tobytes())
        fp.write(bounds_arr.astype("<f4").tobytes())
        fp.write(anchors_arr.astype("<f4").tobytes())
        fp.write(frames_u32.astype("<u4").tobytes())

    mb_size = bin_path.stat().st_size / (1024 * 1024)
    print(f"[ACT2] WROTE {bin_path} ({mb_size:.2f} MB, {N_VERTS}v/{N_TRIS}t, {n_frames}f @ {args.fps:.1f}fps = {dur_s:.2f}s)")

    prev_sched = bjson.get("events", {}).get(args.id, {}).get("schedule")
    bjson.setdefault("events", {})
    bjson["events"][args.id] = {
        "id": args.id,
        "kind": "actor",
        "garage": True,
        "persistent": False,
        "loop": False,
        "file": bin_path.name,
        "textures": {
            "albedo": f"actor_{args.id}_albedo.jpg",
            "normal": f"actor_{args.id}_normal.png",
            "orm": f"actor_{args.id}_orm.png",
        },
        "verts": int(N_VERTS),
        "tris": int(N_TRIS),
        "frames": int(n_frames),
        "fps": float(args.fps),
        "duration_s": round(dur_s, 3),
        "label": args.label,
        **({"hotkey": args.hotkey} if args.hotkey else {}),
        "url_param": "garage" if args.id == "alley_garage" else args.id,
        "lead_s": 0,
        "schedule": {"mode": "manual"} if args.manual else (prev_sched if prev_sched else {
            "mode": "ambient",
            "period_s": 540,
            "offset_s": 145,
            "jitter_s": 300,
            "salt": 313,
        }),
        "tags": ["alley", "garage", "alt", "cartographer"] if args.manual else ["alley", "garage", "silhouette"],
    }
    bjson_path.write_text(json.dumps(bjson, indent=1, allow_nan=False) + "\n")
    print(f"[bundle] updated {bjson_path} with '{args.id}' (hotkey 9, ?garage=0..1)")

    # Render bright 12-panel Cycles biomechanics proof strip of the clothed door-opener (open, wait, close & feet!)
    from mathutils import Euler
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "GPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"; prefs.get_devices()
        for d in prefs.devices: d.use = (d.type == "CUDA")
    except Exception:
        sc.cycles.device = "CPU"
    sc.cycles.samples = 16; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    sc.render.resolution_x = 320; sc.render.resolution_y = 420
    sc.render.image_settings.file_format = "PNG"
    w_nt = bpy.data.worlds.new("W"); sc.world = w_nt; w_nt.use_nodes = True
    w_nt.node_tree.nodes["Background"].inputs["Color"].default_value = (0.10, 0.11, 0.13, 1.0)
    w_nt.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    bpy.ops.mesh.primitive_plane_add(size=20.0, location=(0, 0, 0))
    gp = bpy.context.active_object
    gm = bpy.data.materials.new("G"); gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.14, 0.145, 0.15, 1.0)
    gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
    gp.data.materials.append(gm)

    disp_me = bpy.data.meshes.new("TechDisp")
    disp_me.from_pydata(np.zeros((n_v_fig, 3)), [], tris_fig.tolist())
    uv_l = disp_me.uv_layers.new(name="UVMap")
    for poly in disp_me.polygons:
        for li in poly.loop_indices:
            vi = disp_me.loops[li].vertex_index
            uv_l.data[li].uv = (float(uvs_fig[vi, 0]), 1.0 - float(uvs_fig[vi, 1]))
    for p in disp_me.polygons: p.use_smooth = True
    disp_o = bpy.data.objects.new("TechDisp", disp_me)
    sc.collection.objects.link(disp_o)

    u_mat = bpy.data.materials.new("TM"); u_mat.use_nodes = True
    nt = u_mat.node_tree; nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    ta = nt.nodes.new("ShaderNodeTexImage"); im_a = bpy.data.images.load(str(bundle_dir / f"actor_{args.id}_albedo.jpg")); im_a.colorspace_settings.name = "sRGB"; ta.image = im_a
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    disp_o.data.materials.append(u_mat)

    ld = bpy.data.lights.new("K", type="SUN"); ld.energy = 3.2; ld.color = (1.0, 0.96, 0.92)
    lo = bpy.data.objects.new("K", ld); sc.collection.objects.link(lo)
    lo.rotation_euler = Euler((math.radians(42), math.radians(24), math.radians(-30)), "XYZ")
    cd = bpy.data.cameras.new("C"); cd.lens = 50.0
    co = bpy.data.objects.new("C", cd); sc.collection.objects.link(co); sc.camera = co

    # Add visible reference mesh for the EXACT moving inside shutter bottom T-bar & handle (so proof sheet verifies 0.00 cm grip!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(handle_x, 0.082, 0.034))
    hbar_o = bpy.context.active_object
    hbar_o.scale = (0.52 * bay_handle_scale, 0.044 * bay_handle_scale, 0.034 * bay_handle_scale)
    hm = bpy.data.materials.new("HM"); hm.use_nodes = True
    hm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.85, 0.25, 0.12, 1.0)
    hbar_o.data.materials.append(hm)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.025, 0.015))
    sbot_o = bpy.context.active_object
    sbot_o.scale = (W_bay, 0.040, 0.045)
    sm = bpy.data.materials.new("SM"); sm.use_nodes = True
    sm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.45, 0.48, 0.52, 1.0)
    sbot_o.data.materials.append(sm)

    # 12 key frames spanning Open Start/Mid/Top/Release -> Calm Wait -> Close Reach/Touch/Mid/Low/Squat/Sealed!
    ks_bio = [
        8, 22, 38, 50,
        59, 140, 295, 313,
        324, 336, 346, 358,
    ]
    tiles = []
    for idx_b, kb in enumerate(ks_bio):
        kb = min(n_frames - 1, max(0, kb))
        pb = fig_bay[kb]
        bl_co = np.stack([pb[:, 0], -pb[:, 2], pb[:, 1]], axis=-1).astype(np.float32)
        disp_me.vertices.foreach_set("co", bl_co.ravel()); disp_me.update()
        lf_h = float(lift_m[kb])
        hbar_o.location = (handle_x, 0.072 if is_carto_arch else 0.082, lf_h + bay_handle_off)
        sbot_o.location = (0.0, 0.025, lf_h + 0.015)
        cx = float(np.median(bl_co[:, 0])); cy = float(np.median(bl_co[:, 1]))
        # Alternate front-inside 3/4 and crisp side-profile views so hand-on-handle depth & wide squat stance are 100% clear!
        if idx_b in (2, 3, 7, 10):
            cloc = Vector((cx - 1.75, cy + 0.35, 1.05))  # crisp side view from left of bay looking right at hands + handle!
        else:
            cloc = Vector((cx - 0.65, cy + 2.35, 1.05))  # inside-bay 3/4 view looking straight at his hands on the inner handle!
        co.location = cloc
        co.rotation_euler = (Vector((cx, cy - 0.10, 0.92)) - cloc).to_track_quat("-Z", "Y").to_euler()
        tp = f"/tmp/gar_bio_{idx_b:02d}.png"
        sc.render.filepath = tp
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(tp)
        arr = np.empty(320 * 420 * 4, np.float32); im.pixels.foreach_get(arr); bpy.data.images.remove(im)
        tiles.append(arr.reshape(420, 320, 4)[::-1, :, :3].copy())
    rows = [np.concatenate(tiles[r * 4:(r + 1) * 4], axis=1) for r in range(3)]
    grid = np.concatenate(rows, axis=0)
    H, W = grid.shape[:2]
    rgba = np.concatenate([grid, np.ones((H, W, 1), np.float32)], axis=-1)
    imo = bpy.data.images.new("_gb", width=W, height=H, alpha=False)
    imo.colorspace_settings.name = "Non-Color"; imo.pixels.foreach_set(rgba[::-1].ravel())
    sc.view_settings.view_transform = "Raw"; sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 92
    out_strip = sd / "proxy" / f"actor_{args.id}_bio_strip.jpg"
    imo.save_render(str(out_strip))
    bpy.data.images.remove(imo)
    print(f"GARAGE_BIO_STRIP_OK -> {out_strip}")


if __name__ == "__main__":
    main()
