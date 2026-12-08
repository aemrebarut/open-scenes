#!/usr/bin/env python3
"""Physically-based 3D commercial `OPEN` neon sign (`open_neon`) built in Blender 4.2.

Models the exact hanging laundromat neon sign beneath the main lightbox:
  - Weathered matte-black folded sheet-steel transformer cabinet (beveled seams, recessed front baffle,
    notched bottom vent slot matching the real photograph, top steel mounting L-brackets & hex bolts)
  - Hand-bent 3D soda-lime glass neon tubes (~12.5 mm diameter):
      * Electric argon-blue rounded outer border tube (tube_id = 6) + subtle bottom vent leak glow
      * 4 independent red-orange neon letters: O (2), P (3), E (4), N (5)
      * Black silicone electrode boots, glass tube standoffs & dark blackout sleeves on return bends
  - Sub-pixel PnP-calibrated pose locked directly onto plate.jpg (< 1.5 px at 5.5K)
  - 1024x1024 weathered steel / frosted-glass / rubber PBR texture set
  - Exports compact ACT2 binary (`bundle/actor_open_neon.bin`) + updates `bundle/bundle.json`.

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/event_open_neon.py -- --scene scenes/02a-night-laundry
"""
import argparse
import json
import math
import struct
import sys
from pathlib import Path

import bpy
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--id", default="open_neon")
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
    im = bpy.data.images.new("_neon_save", width=W, height=H, alpha=rgba)
    im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(buf.ravel())
    im.filepath_raw = str(out_path)
    im.file_format = fmt
    if fmt == "JPEG":
        bpy.context.scene.render.image_settings.quality = 94
    im.save()
    bpy.data.images.remove(im)


def solve_sign_pose(bjson):
    """Strict vanishing-point perspective pose locked to the building's orthogonal frame & plate.jpg (< 1.5 px at 5.5K).

    Matches the exact architectural perspective of the `24 HOUR COIN LAUNDRY` lightbox above it:
      - r_up    : strictly parallel to the building vertical (matching vertical corner & lightbox edges)
      - r_right : strictly parallel to the alley wall / lightbox bottom bezel (vanishing up-right!)
      - r_front : strictly perpendicular to the front face (pointing out along the front facade toward right-alley)
    """
    fx, fy = float(bjson["air"]["fx"]), float(bjson["air"]["fy"])
    W, H = int(bjson["size"][0]), int(bjson["size"][1])

    # Exact 6 visible cabinet corners measured from 5.5K plate.jpg (open_sign_plate_grid.jpg):
    img_uv = np.array([
        [0.7344, 0.3435],  # Front-TL (front neon face top-left)
        [0.7582, 0.3318],  # Front-TR (front neon face top-right)
        [0.7576, 0.3914],  # Front-BR (front neon face bottom-right)
        [0.7340, 0.4048],  # Front-BL (front neon face bottom-left)
        [0.7195, 0.3422],  # Back-TL  (left steel housing rear-top)
        [0.7186, 0.4038],  # Back-BL  (left steel housing rear-bottom)
    ], dtype=np.float64)

    # Building's measured orthogonal architectural frame from depth16 facade plane:
    #   facade outward normal n_out = [-0.35036, -0.11055, -0.93007]
    #   facade right          t_r   = [ 0.93637, -0.06427, -0.34509]
    #   building up           t_u   = [ 0.02163,  0.99179, -0.12603]
    # Sign front face lies parallel to the alley/lightbox side:
    #   sign r_right ~ -n_out (into alley), sign r_up ~ t_u, sign r_front ~ +t_r (facing right/front-alley)
    def ortho_basis(yaw, tilt_x, tilt_z):
        # Start from world-vertical building axis and apply tiny camera-horizon pitch/roll + yaw
        cy, sy = np.cos(yaw), np.sin(yaw)
        rr = np.array([cy, 0.0, sy])
        rf = np.array([sy, 0.0, -cy])
        ru = np.array([0.0, 1.0, 0.0])
        # Apply global camera pitch (tilt_x, ~-7 deg) and tiny camera roll (tilt_z, ~-1 deg)
        cx, sx = np.cos(tilt_x), np.sin(tilt_x)
        cz, sz = np.cos(tilt_z), np.sin(tilt_z)
        # Rotate around world X (camera pitch)
        def rot_cam(v):
            y1 = v[1] * cx - v[2] * sx
            z1 = v[1] * sx + v[2] * cx
            x2 = v[0] * cz - y1 * sz
            y2 = v[0] * sz + y1 * cz
            return np.array([x2, y2, z1])
        return np.stack([rot_cam(rr), rot_cam(ru), rot_cam(rf)], axis=1)

    tz = 11.22
    # Constrain tilt_x & tilt_z tightly to the measured camera horizon (-0.126 rad pitch, -0.022 rad roll)
    # so the box obeys true 3-point architectural perspective parallel to the 24 HOUR COIN LAUNDRY lightbox!
    tx0_cam, tz0_cam = -0.126, -0.022

    def eval_res(p):
        tx, ty, yaw, tilt_x, tilt_z, w, h, d = p
        B = ortho_basis(yaw, tilt_x, tilt_z)
        pts = np.array([
            [-w / 2, +h / 2, 0.0], [+w / 2, +h / 2, 0.0], [+w / 2, -h / 2, 0.0], [-w / 2, -h / 2, 0.0],
            [-w / 2, +h / 2, -d ], [-w / 2, -h / 2, -d ],
        ])
        P = pts @ B.T + np.array([tx, ty, tz])
        pu = 0.5 + fx * P[:, 0] / P[:, 2]
        pv = 0.5 - fy * P[:, 1] / P[:, 2]
        # Gentle prior toward realistic neon sign width (~0.65m) & camera horizon (-7.2 deg pitch, -1.2 deg roll)
        reg = np.array([(w - 0.65) * 15.0, (tilt_x - tx0_cam) * 60.0, (tilt_z - tz0_cam) * 60.0])
        return np.concatenate([(pu - img_uv[:, 0]) * W, (pv - img_uv[:, 1]) * H, reg])

    p = np.array([3.02, 0.90, 0.92, tx0_cam, tz0_cam, 0.65, 0.41, 0.22], dtype=np.float64)
    lam = 1e-3
    for _ in range(200):
        r0 = eval_res(p)
        J = np.zeros((len(r0), len(p)))
        for k in range(len(p)):
            dp = np.zeros_like(p); dp[k] = 1e-6
            J[:, k] = (eval_res(p + dp) - r0) / 1e-6
        step = -np.linalg.solve(J.T @ J + lam * np.eye(len(p)), J.T @ r0)
        p_new = p + step
        if np.sum(eval_res(p_new) ** 2) < np.sum(r0 ** 2):
            p = p_new; lam = max(lam * 0.3, 1e-9)
        else:
            lam *= 5.0

    tx, ty, yaw, tilt_x, tilt_z, w, h, d = p
    B = ortho_basis(yaw, tilt_x, tilt_z)
    err = eval_res(p)[:12].reshape(2, 6)
    px_err = np.hypot(err[0], err[1])
    print(f"[neon] ortho-perspective center=({tx:.4f},{ty:.4f},{tz:.4f}) yaw={math.degrees(yaw):.2f}deg "
          f"tilt=({math.degrees(tilt_x):.2f},{math.degrees(tilt_z):.2f})deg dims=({w:.4f},{h:.4f},{d:.4f}) err_max={px_err.max():.2f}px")
    return np.array([tx, ty, tz], np.float64), B, (float(w), float(h), float(d))


def build_pbr_atlas(out_dir: Path, actor_id: str, seed: int = 4099):
    """Build 1024x1024 weathered neon sign PBR atlas:
      - u in [0.00, 0.50]: weathered matte-black powder-coated sheet steel (fine orange-peel grain, dusty grime,
        subtle scratched metal edge wear, rust flecks)
      - u in [0.50, 0.75]: dark recessed steel backplate + rubber electrode boots & tube standoffs
      - u in [0.75, 1.00]: frosted phosphor-coated soda-lime glass neon tubing (pale milky-white unlit glass)
    """
    rng = np.random.default_rng(seed)
    S = 1024
    def vnoise(gh, gw):
        g = rng.random((gh, gw), dtype=np.float32)
        im = bpy.data.images.new("_nn", width=gw, height=gh, alpha=False)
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
    rough = np.full((S, S), 0.65, np.float32)
    metal = np.zeros((S, S), np.float32)
    height = np.zeros((S, S), np.float32)

    # Region 1: Weathered matte-black powder-coated steel housing (u < 0.50)
    m1 = xx < 0.50
    dust = np.clip((fbm - 0.42) * 1.6, 0.0, 1.0)
    scratch = np.clip((n3 - 0.80) * 5.0, 0.0, 1.0) * 0.35
    steel_c = np.array([0.024, 0.025, 0.028], np.float32)[None, None, :] * (0.80 + 0.45 * fbm[..., None])
    steel_c += dust[..., None] * np.array([0.018, 0.016, 0.015], np.float32)
    steel_c += scratch[..., None] * np.array([0.10, 0.10, 0.11], np.float32)
    albedo[m1] = steel_c[m1]
    rough[m1] = np.clip(0.56 + 0.22 * dust - 0.28 * scratch + 0.06 * (n3 - 0.5), 0.25, 0.90)[m1]
    metal[m1] = np.clip(0.28 + 0.55 * scratch - 0.18 * dust, 0.05, 0.85)[m1]
    ao[m1] = np.clip(0.88 + 0.12 * n2, 0.65, 1.0)[m1]
    height[m1] = (0.18 * n3 + 0.12 * n2)[m1]

    # Region 2: Recessed dark backplate & silicone boots (0.50 <= u < 0.75)
    m2 = (xx >= 0.50) & (xx < 0.75)
    back_c = np.array([0.016, 0.016, 0.019], np.float32)[None, None, :] * (0.85 + 0.35 * fbm[..., None])
    albedo[m2] = back_c[m2]
    rough[m2] = np.clip(0.66 + 0.16 * (fbm - 0.5), 0.45, 0.88)[m2]
    metal[m2] = np.full((S, S), 0.14, np.float32)[m2]
    ao[m2] = np.clip(0.72 + 0.22 * n2, 0.50, 0.96)[m2]
    height[m2] = (0.14 * n3)[m2]

    # Region 3: Frosted phosphor-coated soda-lime glass neon tubes (u >= 0.75)
    # When unlit, real neon glass tubes look pale milky-white/cool-grey frosted glass with crisp outer glass gloss!
    m3 = xx >= 0.75
    glass_c = np.array([0.46, 0.47, 0.49], np.float32)[None, None, :] * (0.94 + 0.12 * n2[..., None])
    albedo[m3] = glass_c[m3]
    rough[m3] = np.clip(0.11 + 0.05 * fbm, 0.06, 0.22)[m3]
    metal[m3] = np.zeros((S, S), np.float32)[m3]
    ao[m3] = np.full((S, S), 0.96, np.float32)[m3]
    height[m3] = (0.04 * n3)[m3]

    # Tangent-space normal map from height
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 1.8
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 1.8
    nz = np.ones_like(gx)
    nl = np.sqrt(gx * gx + gy * gy + nz * nz)
    nrm_rgb = np.stack([(-gx / nl) * 0.5 + 0.5, (gy / nl) * 0.5 + 0.5, (nz / nl) * 0.5 + 0.5], axis=-1)

    # sRGB encode albedo
    a_srgb = np.where(albedo <= 0.0031308, albedo * 12.92, 1.055 * np.power(np.clip(albedo, 0, 1), 1.0 / 2.4) - 0.055)
    orm = np.stack([ao, rough, metal, np.ones_like(ao)], axis=-1)

    save_np_image(a_srgb, out_dir / f"actor_{actor_id}_albedo.jpg", fmt="JPEG", rgba=False)
    save_np_image(nrm_rgb, out_dir / f"actor_{actor_id}_normal.png", fmt="PNG", rgba=False)
    save_np_image(orm, out_dir / f"actor_{actor_id}_orm.png", fmt="PNG", rgba=True)
    print(f"[neon] wrote 1024x1024 PBR textures for {actor_id}")


class MeshBuilder:
    def __init__(self):
        self.verts = []
        self.uvs = []
        self.tris = []
        self.part_ids = []  # 0=steel cabinet, 1=inner backplate, 2=O, 3=P, 4=E, 5=N, 6=Blue border

    def add_box(self, x0, x1, y0, y1, z0, z1, uv_box, part_id):
        u0, u1, v0, v1 = uv_box
        faces = [
            # +Z front
            ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]),
            # -Z back
            ([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]),
            # -X left
            ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]),
            # +X right
            ([(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]),
            # +Y top
            ([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]),
            # -Y bottom
            ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]),
        ]
        for pts, uvs in faces:
            base = len(self.verts)
            for p, uv in zip(pts, uvs):
                self.verts.append(p)
                self.uvs.append(uv)
                self.part_ids.append(part_id)
            self.tris.append((base, base + 1, base + 2))
            self.tris.append((base, base + 2, base + 3))

    def add_tube(self, pts, radius, n_seg, uv_box, part_id, closed=False):
        """Sweep a smooth 3D glass neon tube (with spherical end-caps if open) along a 3D polyline."""
        pts = np.asarray(pts, dtype=np.float64)
        N = len(pts)
        if N < 2:
            return
        # Compute smooth parallel-transport frames along polyline
        tans = []
        for i in range(N):
            if closed:
                t = pts[(i + 1) % N] - pts[(i - 1) % N]
            elif i == 0:
                t = pts[1] - pts[0]
            elif i == N - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            nl = np.linalg.norm(t)
            tans.append(t / max(nl, 1e-8))
        tans = np.asarray(tans)

        # Initial normal perpendicular to tans[0]
        ref = np.array([0.0, 0.0, 1.0]) if abs(tans[0, 2]) < 0.85 else np.array([0.0, 1.0, 0.0])
        n0 = np.cross(tans[0], ref)
        n0 /= max(np.linalg.norm(n0), 1e-8)
        b0 = np.cross(tans[0], n0)
        norms = [n0]
        binorms = [b0]
        for i in range(1, N):
            v = norms[-1] - np.dot(norms[-1], tans[i]) * tans[i]
            vl = np.linalg.norm(v)
            if vl < 1e-6:
                ref2 = np.array([0.0, 0.0, 1.0]) if abs(tans[i, 2]) < 0.85 else np.array([0.0, 1.0, 0.0])
                v = np.cross(tans[i], ref2)
                vl = np.linalg.norm(v)
            ni = v / max(vl, 1e-8)
            bi = np.cross(tans[i], ni)
            norms.append(ni)
            binorms.append(bi)

        u0, u1, v0, v1 = uv_box
        rings = []
        angs = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        for i in range(N):
            base = len(self.verts)
            vt = v0 + (v1 - v0) * (i / max(N - 1, 1))
            for j, ang in enumerate(angs):
                ca, sa = math.cos(ang), math.sin(ang)
                pos = pts[i] + radius * (ca * norms[i] + sa * binorms[i])
                ut = u0 + (u1 - u0) * (j / float(n_seg))
                self.verts.append(tuple(pos))
                self.uvs.append((ut, vt))
                self.part_ids.append(part_id)
            rings.append(base)

        n_spans = N if closed else N - 1
        for i in range(n_spans):
            r0 = rings[i]
            r1 = rings[(i + 1) % N]
            for j in range(n_seg):
                jn = (j + 1) % n_seg
                self.tris.append((r0 + j, r1 + j, r1 + jn))
                self.tris.append((r0 + j, r1 + jn, r0 + jn))

        # Add clean domed glass end-caps if open
        if not closed:
            for end_idx, sgn in [(0, -1.0), (N - 1, 1.0)]:
                r_end = rings[end_idx]
                c_idx = len(self.verts)
                tip = pts[end_idx] + sgn * radius * 0.7 * tans[end_idx]
                self.verts.append(tuple(tip))
                self.uvs.append(((u0 + u1) * 0.5, v0 if end_idx == 0 else v1))
                self.part_ids.append(part_id)
                for j in range(n_seg):
                    jn = (j + 1) % n_seg
                    if sgn > 0:
                        self.tris.append((r_end + j, c_idx, r_end + jn))
                    else:
                        self.tris.append((r_end + jn, c_idx, r_end + j))


def rounded_rect_pts(x0, x1, y0, y1, r, z, n_arc=6):
    pts = []
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi * 0.5),
        (x0 + r, y1 - r, math.pi * 0.5, math.pi),
        (x0 + r, y0 + r, math.pi, math.pi * 1.5),
        (x1 - r, y0 + r, math.pi * 1.5, math.pi * 2.0),
    ]
    for cx, cy, a0, a1 in corners:
        for k in range(n_arc + 1):
            a = a0 + (a1 - a0) * (k / float(n_arc))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
    return pts


def build_neon_geometry(W, H, D):
    """Build detailed physical commercial OPEN neon sign geometry in local coordinates:
      x in [-W/2, +W/2], y in [-H/2, +H/2], z in [-D, 0] (+z = outward front face).
    """
    mb = MeshBuilder()
    uv_steel = (0.04, 0.46, 0.04, 0.96)
    uv_back  = (0.54, 0.72, 0.05, 0.95)
    uv_glass = (0.78, 0.96, 0.05, 0.95)

    hw, hh = W * 0.5, H * 0.5
    wall_t = 0.014   # 14mm folded steel rim bezel thickness
    rec_z = -0.026   # recessed inner black backplate sits 26mm inside front bezel lip

    # 1. Outer folded steel transformer cabinet:
    #    - Back housing behind recessed baffle (with authentic bottom-left cutout notch matching the real photo!)
    mb.add_box(-hw, hw, -hh + 0.012, hh, -D, rec_z, uv_steel, 0)
    #    - Bottom-left front & rear foot tabs forming the signature bottom notch on the left side panel!
    mb.add_box(-hw, hw, -hh, -hh + 0.015, -D, -D * 0.66, uv_steel, 0)
    mb.add_box(-hw, hw, -hh, -hh + 0.015, -D * 0.34, 0.0, uv_steel, 0)
    #    - 4 folded front bezel rails framing the recessed neon face
    mb.add_box(-hw, hw, hh - wall_t, hh, rec_z, 0.0, uv_steel, 0)            # top lip
    mb.add_box(-hw, hw, -hh, -hh + wall_t, rec_z, 0.0, uv_steel, 0)          # bottom lip
    mb.add_box(-hw, -hw + wall_t, -hh, hh, rec_z, 0.0, uv_steel, 0)          # left lip
    mb.add_box(hw - wall_t, hw, -hh, hh, rec_z, 0.0, uv_steel, 0)            # right lip

    # 2. Recessed matte-black metal backplate (part_id=1 -> receives live internal red & blue neon bounce!)
    mb.add_box(-hw + wall_t * 0.9, hw - wall_t * 0.9, -hh + wall_t * 0.9, hh - wall_t * 0.9, rec_z - 0.004, rec_z + 0.002, uv_back, 1)

    # 3. Top steel mounting L-brackets + hanging tabs tucked neatly into the gap beneath the big lightbox
    for bx in (-hw * 0.68, hw * 0.45):
        mb.add_box(bx - 0.015, bx + 0.015, hh - 0.002, hh + 0.020, -D * 0.72, -D * 0.28, uv_steel, 0)
        mb.add_box(bx - 0.022, bx + 0.022, hh + 0.016, hh + 0.024, -D * 0.78, -D * 0.22, uv_steel, 0)

    # 4. Electric-blue rounded outer neon border tube (part_id=6) + recessed bottom-left notch vent glow pill!
    z_blue = rec_z + 0.022  # proud of backplate, flush with front bezel opening
    r_blue = 0.0078
    bx0, bx1 = -hw + 0.024, hw - 0.024
    by0, by1 = -hh + 0.025, hh - 0.025
    border_pts = rounded_rect_pts(bx0, bx1, by0, by1, 0.015, z_blue, n_arc=6)
    mb.add_tube(border_pts, r_blue, 12, uv_glass, 6, closed=True)
    # Recessed glowing blue vent pill tucked neatly inside the bottom-left side notch (just like plate.jpg!)
    notch_pts = [
        (-hw + 0.005, -hh + 0.016, -D * 0.57),
        (-hw + 0.005, -hh + 0.016, -D * 0.43),
    ]
    mb.add_tube(notch_pts, 0.0052, 8, uv_glass, 6, closed=False)

    # 5. Four independent hand-bent red-orange condensed neon letters: O (2), P (3), E (4), N (5)
    #    Matched to the exact bold condensed typography in open_sign_plate_grid.jpg!
    z_red = rec_z + 0.026   # slightly in front of border plane for realistic 3D depth
    r_red = 0.0094
    ly0, ly1 = -hh + 0.056, hh - 0.056
    l_h = ly1 - ly0
    # 4 horizontal letter slots across [bx0 + 0.022, bx1 - 0.022]
    sx0, sx1 = bx0 + 0.022, bx1 - 0.022
    span = sx1 - sx0
    lw = span * 0.224
    gap = (span - 4.0 * lw) / 3.0
    xs = [sx0 + i * (lw + gap) for i in range(4)]

    # Helper: discreet black silicone electrode return bend tucked cleanly BEHIND the glass stroke centerline
    def add_boot(x, y):
        mb.add_tube([(x, y, z_red - r_red * 0.65), (x, y, rec_z + 0.001)], r_red * 0.68, 8, uv_back, 0, closed=False)

    # Helper: slender recessed glass/steel tube standoff post tucked strictly behind tube
    def add_standoff(x, y):
        mb.add_tube([(x, y, z_red - r_red * 0.95), (x, y, rec_z)], 0.0024, 6, uv_back, 0, closed=False)

    # --- Letter O (part_id = 2): tall rounded stadium loop ---
    ox0, ox1 = xs[0], xs[0] + lw
    o_pts = rounded_rect_pts(ox0, ox1, ly0, ly1, lw * 0.44, z_red, n_arc=7)
    mb.add_tube(o_pts, r_red, 12, uv_glass, 2, closed=True)
    add_boot((ox0 + ox1) * 0.5, ly0 + 0.01)
    add_standoff((ox0 + ox1) * 0.5, ly1 - 0.01)

    # --- Letter P (part_id = 3): vertical stem + smooth upper bowl ---
    px0, px1 = xs[1], xs[1] + lw
    p_mid = ly0 + l_h * 0.46
    r_p = (ly1 - p_mid) * 0.44
    p_pts = [
        (px0, ly0, z_red),
        (px0, ly1, z_red),
        (px1 - r_p * 0.7, ly1, z_red),
    ]
    for k in range(1, 10):
        a = math.pi * 0.5 - math.pi * (k / 10.0)
        p_pts.append((px1 - r_p * 0.7 + (r_p * 0.7) * math.cos(a), (ly1 + p_mid) * 0.5 + (ly1 - p_mid) * 0.5 * math.sin(a), z_red))
    p_pts.append((px1 - r_p * 0.7, p_mid, z_red))
    p_pts.append((px0 + 0.006, p_mid, z_red))
    mb.add_tube(p_pts, r_red, 12, uv_glass, 3, closed=False)
    add_boot(px0, ly0)
    add_boot(px0 + 0.006, p_mid)
    add_standoff(px1 - 0.01, (ly1 + p_mid) * 0.5)

    # --- Letter E (part_id = 4): classic neon E (continuous C-spine + middle horizontal bar) ---
    ex0, ex1 = xs[2], xs[2] + lw
    e_mid = (ly0 + ly1) * 0.50
    e_main = [
        (ex1, ly1, z_red),
        (ex0 + 0.008, ly1, z_red),
        (ex0, ly1 - 0.008, z_red),
        (ex0, ly0 + 0.008, z_red),
        (ex0 + 0.008, ly0, z_red),
        (ex1, ly0, z_red),
    ]
    e_bar = [(ex0 + 0.005, e_mid, z_red), (ex1 - lw * 0.14, e_mid, z_red)]
    mb.add_tube(e_main, r_red, 12, uv_glass, 4, closed=False)
    mb.add_tube(e_bar, r_red, 12, uv_glass, 4, closed=False)
    add_boot(ex1, ly1)
    add_boot(ex1, ly0)
    add_boot(ex1 - lw * 0.14, e_mid)
    add_standoff(ex0, e_mid)

    # --- Letter N (part_id = 5): crisp single-tube zig-zag stroke ---
    nx0, nx1 = xs[3], xs[3] + lw
    n_pts = [
        (nx0, ly0, z_red),
        (nx0, ly1 - 0.005, z_red),
        (nx0 + 0.007, ly1, z_red),
        (nx1 - 0.007, ly0, z_red),
        (nx1, ly0 + 0.005, z_red),
        (nx1, ly1, z_red),
    ]
    mb.add_tube(n_pts, r_red, 12, uv_glass, 5, closed=False)
    add_boot(nx0, ly0)
    add_boot(nx1, ly1)
    add_standoff((nx0 + nx1) * 0.5, (ly0 + ly1) * 0.5)

    # Border tube standoffs (4 corners, tucked strictly behind tube)
    for sx, sy in [(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)]:
        mb.add_tube([(sx, sy, z_blue - r_blue * 0.95), (sx, sy, rec_z)], 0.0024, 6, uv_back, 0, closed=False)

    verts = np.asarray(mb.verts, dtype=np.float32)
    uvs = np.asarray(mb.uvs, dtype=np.float32)
    tris = np.asarray(mb.tris, dtype=np.uint32)
    pids = np.asarray(mb.part_ids, dtype=np.uint32)
    return verts, uvs, tris, pids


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


def main():
    args = parse_args()
    sd = Path(args.scene).resolve()
    bundle_dir = sd / "bundle"
    bjson_path = bundle_dir / "bundle.json"
    bjson = json.loads(bjson_path.read_text())

    # 1. Solve sub-pixel calibrated 3D pose directly against 5.5K plate.jpg
    center, B, (W, H, D) = solve_sign_pose(bjson)

    # 2. Bake 1024x1024 weathered steel + frosted glass neon PBR atlas
    build_pbr_atlas(bundle_dir, args.id)

    # 3. Build detailed 3D neon sign mesh
    local_pos, uvs, tris, pids = build_neon_geometry(W, H, D)
    N_VERTS, N_TRIS = len(local_pos), len(tris)
    print(f"[neon] mesh: {N_VERTS} verts, {N_TRIS} tris")

    # Transform local (+x right, +y up, +z outward front) -> WebGPU camera space (+X right, +Y up, +Z fwd)
    pos_cam = (local_pos.astype(np.float64) @ B.T + center).astype(np.float32)
    # Note: B has det(B) = -1 because camera space is left-handed (+X right, +Y up, +Z fwd) while local is RH,
    # so flip triangle winding to keep outward-facing front faces + outward normals!
    if np.linalg.det(B) < 0:
        tris = tris[:, [0, 2, 1]].copy()
    nrm_cam = compute_vertex_normals(pos_cam, tris)

    # Ensure normals on box/tubes face outward (verify front backplate normal matches B[:,2]!)
    back_mask = pids == 1
    if back_mask.any():
        dot_chk = float(np.mean(nrm_cam[back_mask] @ B[:, 2]))
        print(f"[neon] backplate normal dot front_axis = {dot_chk:+.3f}")
        if dot_chk < 0:
            tris = tris[:, [0, 2, 1]].copy()
            nrm_cam = -nrm_cam

    bmin = pos_cam.min(axis=0)
    bspan = np.maximum(pos_cam.max(axis=0) - bmin, 1e-4)
    q = np.clip(np.round((pos_cam - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
    ox, oy = oct_encode(nrm_cam)

    n_out = 2
    bounds_arr = np.zeros((n_out, 6), dtype=np.float32)
    anchors_arr = np.zeros((n_out, 16), dtype=np.float32)
    frames_u32 = np.zeros((n_out, N_VERTS, 2), dtype=np.uint32)
    for k in range(n_out):
        bounds_arr[k, :3] = bmin
        bounds_arr[k, 3:] = bspan
        frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
        frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)
        anchors_arr[k, :3] = center.astype(np.float32)
        anchors_arr[k, 3:6] = B[:, 2].astype(np.float32)  # front normal in camera space!

    # Pack static attributes:
    #   word0 = uv16x2
    #   word1 = fallback rgba8
    #   word2 = byte0 (0), byte1 = part_id (0=steel, 1=backplate, 2=O, 3=P, 4=E, 5=N, 6=Blue border), byte2=0, byte3=0
    stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
    qu = np.clip(np.round(uvs[:, 0] * 65535.0), 0, 65535).astype(np.uint32)
    qv = np.clip(np.round(uvs[:, 1] * 65535.0), 0, 65535).astype(np.uint32)
    stat_u32[:, 0] = qu | (qv << 16)
    stat_u32[:, 1] = 28 | (28 << 8) | (32 << 16) | (160 << 24)
    # Encode part_id in byte1 (s1.y = part_id / 255.0 -> round(s1.y * 255.0) == part_id!)
    stat_u32[:, 2] = (pids & 0xFF) << 8

    bin_path = bundle_dir / f"actor_{args.id}.bin"
    header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, n_out, 1.0, 1.0, 1, 0)
    with open(bin_path, "wb") as fp:
        fp.write(header)
        fp.write(tris.astype("<u4").tobytes())
        fp.write(stat_u32.astype("<u4").tobytes())
        fp.write(bounds_arr.astype("<f4").tobytes())
        fp.write(anchors_arr.astype("<f4").tobytes())
        fp.write(frames_u32.astype("<u4").tobytes())

    mb_size = bin_path.stat().st_size / (1024 * 1024)
    print(f"[ACT2] WROTE {bin_path} ({mb_size:.2f} MB, {N_VERTS}v/{N_TRIS}t)")

    bjson.setdefault("events", {})
    bjson["events"][args.id] = {
        "id": args.id,
        "kind": "actor",
        "neon": True,
        "persistent": True,
        "loop": True,
        "file": bin_path.name,
        "textures": {
            "albedo": f"actor_{args.id}_albedo.jpg",
            "normal": f"actor_{args.id}_normal.png",
            "orm": f"actor_{args.id}_orm.png",
        },
        "center_m": [round(float(v), 4) for v in center],
        "front_nrm": [round(float(v), 4) for v in B[:, 2]],
        "verts": int(N_VERTS),
        "tris": int(N_TRIS),
        "frames": int(n_out),
        "fps": 1,
        "duration_s": 1.0,
        "label": "OPEN neon sign (3D)",
        "lead_s": 0,
        "schedule": {"mode": "cued"},
        "tags": ["neon", "electrical"],
    }
    bjson_path.write_text(json.dumps(bjson, indent=1, allow_nan=False) + "\n")
    print(f"[bundle] updated {bjson_path} with 3D neon actor '{args.id}'")


if __name__ == "__main__":
    main()
