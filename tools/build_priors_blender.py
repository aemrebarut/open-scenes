"""tools/build_priors_blender.py — scene_priors.json → sculpted dungeon .hmesh + PBR bundle (headless Blender 5.3+).

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_priors_blender.py -- \
        --priors scenes/04-pop-dungeon/scene_priors.json --out scenes/04-pop-dungeon/bundle [--res 1k|2k] [--offline]

Reads ANY scene_priors.json (wiki/live_world_v2.md §1: one source of truth) and dresses every solid,
interactable and torch in place. No room coordinate is typed here; every piece is derived from a solid's
AABB, a ledge, an interactable or a torch, and every structural vertex stays inside its solid's AABB (only the
torch sconces sit in open air), so visuals cannot drift from colliders (tests/pop/art_export.test.mjs).

  stone_floor    beveled flagstones flush with solid.max z; exposed faces >= 0.6 m tall get ashlar courses,
                 and faces carrying a priors ledge get a rounded cornice course (the grip edge) over recessed
                 courses below it.
  stone_wall     ashlar masonry on exposed faces, recessed pointed niches on camera-facing back walls, and
                 a four-centred Persian arch (voussoir ring + alfiz frame) cut into any wall resting on
                 jambs (the doorway spandrels) — always above the spandrel's min z (walk clearance).
  stone_pillar   tall slim solids → fluted column with plinth, torus and stepped capital; solids under a
                 spandrel → ashlar pier with impost; wide solids → pointed portal with a studded door.
  wood_lintel    chamfered timber joists flush with solid.min z, iron straps, masonry above.
  iron_gate      portcullis: two grilles of octagonal bars flush with the collider's contact faces,
                 full-depth riveted rails + top beam, spiked feet.
  loose_stone    cracked, chipped slab pieces + underside rubble, top flush with solid.max z.
  pressure_plate bronze slab with raised border + 8-point star; flush stone frame sunk into the floor.
  iron_spikes    forged pyramid spikes on a stone bed.
  torches        forged iron sconce (wall plate, arm, brace, cup) below each torch.pos, ray-cast onto the
                 sculpted wall/pillar behind it; nothing comes within 0.13 m of the flame point.

Outputs in --out (binaries are gitignored; art_manifest.json is tracked):
  dungeon_static_<material>.hmesh, dungeon_cutaway_<material>.hmesh   one draw/material each
  prop_<interactableId>.hmesh   moving solids (gate, loose tiles, plate) at their rest pose in world
                                metres; the renderer adds room_sim's dx/dz as a translation.
  mat_<material>_{alb,nrm,orm}.jpg   sRGB albedo · tangent normal · R=AO G=Roughness B=Metallic
  probe_{scan,procedural}_{alb,nrm}.png   lossless height-ramp probes of the texture path (see below)
  art_manifest.json

HMSH v1: "HMSH", u32 version=1, u32 nv, u32 nt; nv × 12 f32 (pos3, nrm3, uv2, extra4 = styleId, ao, wear, 1);
nt × 3 u32, CCW seen from outside. UVs are world metres / tileMeters (box projection, per-stone offset).

Textures: real CC0 Poly Haven scans (api.polyhaven.com) cached in <scene>/assets/polyhaven/ (gitignored),
mean luminance and hue matched to renderer_3d.js MATERIAL_PALETTE so graybox lighting carries over. Any
download failure (or --offline) falls back to a deterministic, seamless NumPy texture for that material.

Texture orientation (renderer_3d.js contract): images are uploaded top row first (createImageBitmap,
no flip) and sampled with the mesh UV as-is, so texel row 0 is v = 0; the shader's tangent frame has
T = dP/du, B = dP/dv and decodes N = T*n.x + B*n.y + N*n.z. In memory every map is held in Blender row
order (row 0 = image bottom), where an OpenGL normal map's +Y (green) points toward +row. write_image()
writes rows reversed, so the file's top row is memory row 0: +row becomes +v and OpenGL +Y lands on B.
Albedo/ORM get the same flip so all three stay registered. probe_* is a one-direction height ramp put
through both texture paths (an independent pure-Python PNG "scan" read back via read_image, and
height_to_normal); tests/pop/art_export.test.mjs decodes it as the renderer does and checks relief.
"""

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import tempfile
import urllib.request
import zlib
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = Path(__file__).resolve().parent.parent
RENDERER_JS = REPO / 'web' / 'engine' / 'renderer_3d.js'
USER_AGENT = 'open-scenes-asset-builder/1.0'
EPS = 1e-4

# priors material → (CC0 Poly Haven asset id, metres per texture repeat ≈ the scan's real-world size).
# Pattern-free surface scans only: the sculpted geometry already provides every stone joint.
POLYHAVEN = {
    'stone_floor': ('sandstone_cracks', 2.0),
    'stone_wall': ('rock_surface', 2.0),
    'stone_pillar': ('worn_rock_natural_01', 2.0),
    'loose_stone': ('rock_boulder_cracked', 1.39),
    'wood_lintel': ('rough_wood', 1.0),
    'iron_gate': ('rusty_metal_sheet', 1.2),
    'iron_spikes': ('rusty_metal_sheet', 0.8),
    'pressure_plate': ('rusty_metal_sheet', 1.0),
}
DEFAULT_TILE = 1.5
MOVING_KINDS = {'gate', 'loose_tile', 'pressure_plate'}  # interactables whose solid room_sim offsets
IRON = 'iron_gate'        # forged-iron set reused by sconces, straps and door bands
SMOOTH_DEG = 35.0         # corner normals split above this dihedral angle
BEVEL_MIN_DEG = 30.0      # only edges sharper than this get beveled
PLANE = {0: (1, 2), 1: (0, 2), 2: (0, 1)}  # in-plane axes for a face/prism along `axis`

# Dressing dimensions (metres).
FLAG = dict(course=0.72, lens=(0.6, 1.15), depth=0.06, bevel=0.006, gap=0.003)
ASHLAR = dict(course=0.45, lens=(0.6, 1.15), depth=0.12, bevel=0.014, gap=0.004, chip=0.3)
SOFFIT = dict(course=0.9, lens=(0.8, 1.3), depth=0.08, bevel=0.012, gap=0.004)
CHIP = (0.025, 0.055)     # spalled-corner size range; only corners inside a face (its edges stay crisp)
DRESS_MIN_HEIGHT = 0.6    # floor faces shorter than this stay a plain slab
# Ledge (grip edge) profile, top down: monumental coping course, stepped molding, recessed lower courses.
LEDGE = dict(coping_h=0.20, coping_lens=(0.85, 1.45), coping_bevel=0.045,
             mold_h=0.14, mold_lens=(0.7, 1.2), mold_inset=0.02, mold_bevel=0.025,
             lower_course=0.52, lower_lens=(0.65, 1.35), lower_inset=0.045, lower_jitter=0.012)
# Camera-facing back walls: deep skin with recessed four-centred blind-arch bays and one high barred window.
BAY = dict(depth=0.28, low=2.2, margin=0.15, torch_clear=0.7, edge=0.3, max_span=3.6, min_span=1.25, pier=0.12,
           pilaster=0.14, ring=0.16, apex_below_top=0.55, sill_h=0.12, sill_over=0.06, head_inset=0.03)
WINDOW = dict(z0=3.15, z1=4.45, hw=0.525, frame=0.10, front=0.14, depth=0.34, bar_gap=0.025, bar_r=0.018, clear=0.85)
VAULT = dict(rib=0.36, h=0.34, spring=0.06, rise=0.26, bay_max=3.8, segs=7)   # ceiling ribs + segmental bays
LINTEL = dict(corbel_w=0.36, corbel_h=0.88, tiers=(0.10, 0.07, 0.04), above_inset=0.04, infill_recess=0.06,
              bracket=((0.10, 0.16, 0.24), (0.16, 0.23, 0.36), (0.22, 0.30, 0.48)), bracket_drop=0.32)
CORE_OVERLAP = 0.02
PLATE_FRAME = 0.08


# ───────────────────────────── small utils ─────────────────────────────

def seeded(key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'little'))


def inside(box, p, eps=1e-6):
    return all(box[0][i] - eps <= p[i] <= box[1][i] + eps for i in range(3))


def overlap_1d(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def rect_sub(r, h):
    """r − h for rects (a0, a1, b0, b1) → list of up to 4 rects."""
    a0, a1, b0, b1 = r
    if overlap_1d(a0, a1, h[0], h[1]) <= 0 or overlap_1d(b0, b1, h[2], h[3]) <= 0:
        return [r]
    out = []
    if h[2] > b0:
        out.append((a0, a1, b0, h[2]))
    if h[3] < b1:
        out.append((a0, a1, h[3], b1))
    mb0, mb1 = max(b0, h[2]), min(b1, h[3])
    if h[0] > a0:
        out.append((a0, h[0], mb0, mb1))
    if h[1] < a1:
        out.append((h[1], a1, mb0, mb1))
    return out


def clip_rects(r, holes, min_dim=0.04):
    rects = [r]
    for h in holes:
        rects = [q for p in rects for q in rect_sub(p, h)]
    return [q for q in rects if q[1] - q[0] >= min_dim and q[3] - q[2] >= min_dim]


def point3(axis, w, u, v):
    p = [0.0, 0.0, 0.0]
    a, b = PLANE[axis]
    p[axis], p[a], p[b] = w, u, v
    return p


def parse_palette():
    """styleId / baseColor / roughness / metallic per material, read from renderer_3d.js (no duplication)."""
    src = RENDERER_JS.read_text()
    pat = re.compile(r'(\w+):\s*\{\s*baseColor:\s*\[([^\]]+)\],\s*roughness:\s*([\d.]+),\s*metallic:\s*([\d.]+),\s*styleId:\s*(\d+)')
    pal = {m[1]: dict(base=[float(x) for x in m[2].split(',')], rough=float(m[3]), metal=float(m[4]), style=int(m[5]))
           for m in pat.finditer(src)}
    if 'default' not in pal:
        raise RuntimeError(f'could not parse MATERIAL_PALETTE from {RENDERER_JS}')
    return pal


# ───────────────────────────── bmesh primitives ─────────────────────────────

def _dedupe(poly):
    out = []
    for p in poly:
        if not out or abs(p[0] - out[-1][0]) + abs(p[1] - out[-1][1]) > 1e-5:
            out.append(tuple(p))
    while len(out) > 1 and abs(out[0][0] - out[-1][0]) + abs(out[0][1] - out[-1][1]) <= 1e-5:
        out.pop()
    return out


def bm_prism(poly, axis, lo, hi):
    """Closed prism of a simple 2D polygon (PLANE[axis] coords) extruded along `axis` from lo to hi."""
    poly = _dedupe(poly)
    bm = bmesh.new()
    v0 = [bm.verts.new(point3(axis, lo, u, v)) for u, v in poly]
    v1 = [bm.verts.new(point3(axis, hi, u, v)) for u, v in poly]
    bm.faces.new(v0[::-1])
    bm.faces.new(v1)
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((v0[i], v0[j], v1[j], v1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def bm_box(mn, mx):
    return bm_prism([(mn[0], mn[1]), (mx[0], mn[1]), (mx[0], mx[1]), (mn[0], mx[1])], 2, mn[2], mx[2])


def bm_obox(center, ax, ay, az):
    """Oriented box from a centre and three half-axis vectors."""
    c, ax, ay, az = Vector(center), Vector(ax), Vector(ay), Vector(az)
    bm = bmesh.new()
    vs = [bm.verts.new(c + sx * ax + sy * ay + sz * az) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    for q in ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)):
        bm.faces.new([vs[i] for i in q])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def bm_loft(rings, apex=None):
    """Closed loft through rings of equal vertex count; optional apex replaces the last cap."""
    bm = bmesh.new()
    vr = [[bm.verts.new(p) for p in ring] for ring in rings]
    n = len(rings[0])
    for r0, r1 in zip(vr, vr[1:]):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    bm.faces.new(vr[0][::-1])
    if apex is None:
        bm.faces.new(vr[-1])
    else:
        va = bm.verts.new(apex)
        for i in range(n):
            bm.faces.new((vr[-1][i], vr[-1][(i + 1) % n], va))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def bm_hull(points):
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in points]
    res = bmesh.ops.convex_hull(bm, input=vs)
    junk = list({g for g in res['geom_interior'] + res['geom_unused'] if isinstance(g, bmesh.types.BMVert)})
    if junk:
        bmesh.ops.delete(bm, geom=junk, context='VERTS')
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    return bm


def ngon(cx, cy, r, n=8, rot=math.pi / 8):
    """Regular n-gon (2D); the default octagon has flats facing the axes."""
    return [(cx + r * math.cos(rot + 2 * math.pi * i / n), cy + r * math.sin(rot + 2 * math.pi * i / n)) for i in range(n)]


def chip(poly, i, c):
    """Replaces polygon vertex i by two points c metres along its adjacent edges (a chipped corner)."""
    v, a, b = np.asarray(poly[i]), np.asarray(poly[i - 1]), np.asarray(poly[(i + 1) % len(poly)])
    pa = v + c * (a - v) / np.linalg.norm(a - v)
    pb = v + c * (b - v) / np.linalg.norm(b - v)
    return poly[:i] + [tuple(pa), tuple(pb)] + poly[i + 1:]


def bm_chipped_stone(axis, w0, w1, front_hi, rect, face, rng, bevel, chip_prob):
    """Block on a PLANE[axis] rect (u0, u1, v0, v1) extruded w0..w1 along axis, its visible face at w1 (front_hi) or
    w0. With chip_prob, each of up to two corners strictly inside `face` (the whole dressed face: its outer edges meet
    other solids, the void or a walking / bearing surface, so they stay crisp) is spalled: the corner is truncated by
    a plane through points c along both face edges and ~c deep. The chip is shallow and convex, so it never opens a
    view through the skin, and its edges stay longer than 2.5 bevels (no bevel slivers)."""
    u0, u1, v0, v1 = rect
    m = min(u1 - u0, v1 - v0)
    c_lo, c_hi = max(CHIP[0], 2.5 * bevel), min(CHIP[1], 0.2 * m, 0.8 * (w1 - w0))
    corners = [(u, v) for v in (v0, v1) for u in (u0, u1)]
    inner = lambda x, lo, hi: lo + EPS < x < hi - EPS
    picks = [(u, v) for u, v in corners if inner(u, face[0], face[1]) and inner(v, face[2], face[3])
             and rng.random() < chip_prob][:2] if chip_prob > 0 and m >= 0.25 and c_lo <= c_hi else []
    if not picks:
        return bm_box(point3(axis, w0, u0, v0), point3(axis, w1, u1, v1))
    front, back, into = (w1, w0, -1.0) if front_hi else (w0, w1, 1.0)
    pts = [point3(axis, back, u, v) for u, v in corners]
    for u, v in corners:
        if (u, v) not in picks:
            pts.append(point3(axis, front, u, v))
            continue
        c = rng.uniform(c_lo, c_hi)
        su, sv = (1.0 if u == u0 else -1.0), (1.0 if v == v0 else -1.0)
        pts += [point3(axis, front, u + su * c, v), point3(axis, front, u, v + sv * c),
                point3(axis, front + into * c * rng.uniform(0.6, 1.0), u, v)]
    return bm_hull(pts)


# ───────────────────────────── arches ─────────────────────────────

def four_centered_arch(h, rise, n_haunch=8, n_crown=14):
    """Persian four-centred pointed arch of half-span h: points (s, z) from (−h, 0) over the apex to (h, 0)."""
    r1 = 0.35 * h
    a = h - r1
    sol = None
    for deg in range(32, 4, -2):
        th = math.radians(deg)
        den = 2 * (a * math.cos(th) - rise * math.sin(th) + r1)
        if den <= 1e-6:
            continue
        k = (a * a + rise * rise - r1 * r1) / den
        if a - k * math.cos(th) < 0:  # crown centre beyond the axis → pointed apex
            sol = (th, k)
            break
    right = []
    if sol is None:  # two-centred fallback (rise > h)
        cx = (h * h - rise * rise) / (2 * h)
        r = h - cx
        t1 = math.atan2(rise, -cx)
        right = [(cx + r * math.cos(t1 * i / n_crown), r * math.sin(t1 * i / n_crown)) for i in range(n_crown + 1)]
    else:
        th, k = sol
        r2 = k + r1
        cx, cz = a - k * math.cos(th), -k * math.sin(th)
        right = [(a + r1 * math.cos(th * i / n_haunch), r1 * math.sin(th * i / n_haunch)) for i in range(n_haunch + 1)]
        t0 = math.atan2(right[-1][1] - cz, right[-1][0] - cx)
        t1 = math.atan2(rise - cz, -cx)
        for i in range(1, n_crown + 1):
            t = t0 + (t1 - t0) * i / n_crown
            right.append((cx + r2 * math.cos(t), cz + r2 * math.sin(t)))
        right[-1] = (0.0, rise)
    left = [(-s, z) for s, z in right]
    return left + right[::-1][1:]


def resample(poly, fracs):
    pts = np.asarray(poly, dtype=np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.asarray(fracs) * cum[-1]
    return np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], axis=1), cum[-1]


def arch_profile(h, rise):
    """Right half of four_centered_arch(h, rise), apex → springing, as arrays (s increasing, z decreasing):
    height at offset s is np.interp(s, s_arr, z_arr), half-width at height z is np.interp(z, z_arr[::-1], s_arr[::-1])."""
    pts = np.asarray(four_centered_arch(h, rise))
    right = pts[len(pts) // 2:]
    return right[:, 0], right[:, 1]


def voussoirs(g, rng, intra, extra, axis, w0, w1):
    """Ring of beveled voussoir stones between an intrados and an extrados polyline, extruded w0..w1 along axis."""
    li, le = resample(intra, [1.0])[1], resample(extra, [1.0])[1]
    n = max(5, int(round(li / 0.38)) | 1)
    gi, ge = 0.004 / li, 0.004 / le
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        pi, _ = resample(intra, np.linspace(f0 + gi, f1 - gi, 4))
        pe, _ = resample(extra, np.linspace(f1 - ge, f0 + ge, 4))
        g.add(bm_prism([tuple(p) for p in pi] + [tuple(p) for p in pe], axis, w0, w1), rng, bevel=0.012, segs=2)


# ───────────────────────────── textures ─────────────────────────────

def http_get(url, timeout=60):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=timeout) as r:
        return r.read()


def fetch_polyhaven(asset, res, cache):
    """Downloads (md5-verified, cached) Diffuse / nor_gl / arm JPGs for a Poly Haven texture."""
    d = cache / asset
    d.mkdir(parents=True, exist_ok=True)
    files = json.loads(http_get(f'https://api.polyhaven.com/files/{asset}'))
    out = {}
    for key, name in (('alb', 'Diffuse'), ('nrm', 'nor_gl'), ('orm', 'arm')):
        entry = files[name][res]['jpg']
        path = d / Path(entry['url']).name
        if not (path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == entry['md5']):
            data = http_get(entry['url'])
            if hashlib.md5(data).hexdigest() != entry['md5']:
                raise RuntimeError(f'md5 mismatch for {entry["url"]}')
            path.write_bytes(data)
        out[key] = path
    return out


def read_image(path):
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[:, :, :3]


def write_image(path, rgb, quality=92):
    """Writes a memory-order map (row 0 = image bottom, OpenGL +Y toward +row) so that the file's TOP row
    is memory row 0: the renderer uploads top-first and samples v = row/height, so +row → +v → B (module
    docstring). Format from the suffix: .jpg (shipped maps) or .png (lossless probes)."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(path.stem, w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.concatenate([np.clip(rgb[::-1], 0, 1), np.ones((h, w, 1), np.float32)], axis=2).astype(np.float32)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    if path.suffix.lower() == '.png':
        img.file_format = 'PNG'
        img.save(filepath=str(path))
    else:
        img.file_format = 'JPEG'
        img.save(filepath=str(path), quality=quality)
    bpy.data.images.remove(img)


def write_png_topfirst(path, rgb):
    """Minimal pure-Python 8-bit RGB PNG writer (rows top-first by definition of PNG) — used only to fake an
    external scan for the orientation probe, independent of Blender's image I/O."""
    h, w, _ = rgb.shape
    px = np.clip(np.round(rgb * 255), 0, 255).astype(np.uint8)
    raw = b''.join(b'\x00' + px[r].tobytes() for r in range(h))

    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)
    path.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                     + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


def height_to_normal(hgt, strength):
    """Memory-order heightfield → OpenGL tangent normal in [0,1] (+x = +col, +y = +row), seamless."""
    gx = (np.roll(hgt, -1, axis=1) - np.roll(hgt, 1, axis=1)) * 0.5 * strength
    gy = (np.roll(hgt, -1, axis=0) - np.roll(hgt, 1, axis=0)) * 0.5 * strength
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], axis=2)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    return (nrm * 0.5 + 0.5).astype(np.float32)


def write_normal_probes(out):
    """Height rises toward the image TOP of a fake OpenGL scan (PNG rows top-first, green < 0.5 there, as
    in Poly Haven nor_gl) and toward +row in the procedural path. Both go through read/write exactly like
    real maps. Albedo carries the height as grey so a reader can recover the true uphill direction."""
    n = 64
    ramp = np.linspace(0.1, 0.9, n, dtype=np.float32)
    files = {}
    hgt_file = np.repeat(ramp[::-1, None], n, axis=1)            # file order: row 0 = top = high
    hgt_mem = hgt_file[::-1]                                      # memory order (row 0 = bottom)
    nrm_mem = height_to_normal(hgt_mem, 8.0)
    with tempfile.TemporaryDirectory() as tmp:
        src = {'alb': Path(tmp) / 'probe_src_alb.png', 'nrm': Path(tmp) / 'probe_src_nrm.png'}
        write_png_topfirst(src['alb'], np.repeat(hgt_file[:, :, None], 3, axis=2))
        write_png_topfirst(src['nrm'], nrm_mem[::-1])             # stored top-first like any scan file
        scan = {k: read_image(v) for k, v in src.items()}
    for kind, maps in (('scan', scan),
                       ('procedural', {'alb': np.repeat(hgt_mem[:, :, None], 3, axis=2), 'nrm': nrm_mem})):
        files[kind] = {}
        for k, img in maps.items():
            fn = f'probe_{kind}_{k}.png'
            write_image(out / fn, img)
            files[kind][k] = fn
    return files


def match_albedo(srgb, target_lin, tint=0.6):
    """Matches mean luminance to the palette baseColor and re-tints `tint` of the way toward its hue.

    Luminance-based on purpose: per-channel gains amplify the weak channels of strongly coloured scans
    (rust → cyan). Returns sRGB-encoded albedo (the shader decodes ^2.2).
    """
    lum_w = np.array([0.2126, 0.7152, 0.0722], np.float32)
    target = np.asarray(target_lin, np.float32)
    lin = np.power(np.clip(srgb, 0, 1), 2.2)
    lin *= np.clip(float(target @ lum_w) / max(float((lin @ lum_w).mean()), 1e-4), 0.2, 5.0)
    tinted = (lin @ lum_w)[..., None] * (target / max(float(target @ lum_w), 1e-4))
    return np.power(np.clip((1 - tint) * lin + tint * tinted, 0, 1), 1 / 2.2).astype(np.float32)


def periodic_noise(n, rng, beta, aniso=(1.0, 1.0)):
    """Seamless 1/f^beta noise in [0, 1] (FFT-filtered white noise is periodic by construction)."""
    fy = np.fft.fftfreq(n)[:, None] * aniso[1]
    fx = np.fft.fftfreq(n)[None, :] * aniso[0]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spec = np.fft.fft2(rng.standard_normal((n, n))) / f ** beta
    spec[0, 0] = 0
    x = np.real(np.fft.ifft2(spec))
    return ((x - x.min()) / (x.max() - x.min() + 1e-9)).astype(np.float32)


def procedural_maps(name, pal, size):
    """Deterministic seamless alb/nrm/orm for a material when its scan is unavailable."""
    rng = seeded('tex:' + name)
    kind = 'wood' if 'wood' in name else 'metal' if any(k in name for k in ('iron', 'metal', 'plate', 'bronze')) else 'stone'
    base = np.asarray(pal['base'], np.float32)
    n1, n2, n3 = (periodic_noise(size, rng, b) for b in (1.6, 1.0, 2.2))
    rough = np.full((size, size), pal['rough'], np.float32)
    metal = np.full((size, size), pal['metal'], np.float32)
    if kind == 'wood':
        warp = periodic_noise(size, rng, 1.8, aniso=(1.0, 10.0))
        y = np.arange(size, dtype=np.float32)[:, None] / size
        hgt = 0.55 * (0.5 + 0.5 * np.sin(2 * np.pi * (14 * y + 3.0 * warp))) + 0.45 * n2
        tone = 0.6 + 0.7 * hgt
        rough += 0.1 * (n2 - 0.5)
    elif kind == 'metal':
        rust = np.clip((n3 - 0.55) / 0.15, 0, 1)
        hgt = 0.7 * n1 + 0.3 * n2 + 0.3 * rust
        tone = (0.8 + 0.35 * n2) * (1 - 0.3 * rust)
        rough = np.clip(rough + 0.45 * rust + 0.08 * (n2 - 0.5), 0, 1)
        metal = metal * (1 - 0.7 * rust)
    else:
        crack = 1 - np.clip(np.abs(n3 - 0.5) / 0.02, 0, 1)
        hgt = 0.7 * n1 + 0.3 * n2 - 0.3 * crack
        tone = (0.7 + 0.6 * hgt) * (1 - 0.35 * crack)
        rough += 0.1 * (n2 - 0.5)
    alb = np.power(np.clip(tone[:, :, None] * np.ones(3, np.float32), 0, 1), 1 / 2.2)
    alb = match_albedo(alb, base)
    nrm = height_to_normal(hgt, 6.0)
    ao = np.clip(0.55 + 0.45 * (hgt - hgt.min()) / (np.ptp(hgt) + 1e-6), 0, 1)
    orm = np.stack([ao, np.clip(rough, 0.04, 1), np.clip(metal, 0, 1)], axis=2)
    return alb, nrm, orm.astype(np.float32)


def build_material(name, pal, out, cache, res, offline, size):
    asset, tile = POLYHAVEN.get(name, (None, DEFAULT_TILE))
    files = {k: f'mat_{name}_{k}.jpg' for k in ('alb', 'nrm', 'orm')}
    source, license_ = 'procedural', 'CC0 (generated)'
    maps = None
    if asset and not offline:
        try:
            src = fetch_polyhaven(asset, res, cache)
            maps = (match_albedo(read_image(src['alb']), pal['base']), read_image(src['nrm']), read_image(src['orm']))
            source, license_ = f'polyhaven:{asset}@{res}', 'CC0 (polyhaven.com)'
        except Exception as e:  # noqa: BLE001 — any network/format failure → deterministic fallback
            print(f'[build_priors] {name}: Poly Haven {asset} unavailable ({e}); using procedural fallback', flush=True)
    if maps is None:
        maps = procedural_maps(name, pal, size)
    for key, img in zip(('alb', 'nrm', 'orm'), maps):
        write_image(out / files[key], img)
    h, w, _ = maps[0].shape
    print(f'[build_priors] material {name}: {source} {w}x{h}', flush=True)
    return dict(files, source=source, license=license_, tileMeters=tile, size=[w, h], styleId=pal['style'])


# ───────────────────────────── mesh groups ─────────────────────────────

class Group:
    """One exported .hmesh: a bmesh accumulating closed, beveled, UV'd pieces of a single material."""

    def __init__(self, gid, material, tile, style, cutaway=False, solid_id=None, interactable_id=None):
        self.id, self.material, self.tile, self.style = gid, material, tile, style
        self.cutaway, self.solid_id, self.interactable_id = cutaway, solid_id, interactable_id
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new('UVMap')
        self.ao = self.bm.faces.layers.float.new('ao')
        self.wear = self.bm.faces.layers.float.new('wear')

    def add(self, piece, rng, bevel=0.0, segs=1, ao=1.0):
        """Bevels + triangulates a closed piece in its own bmesh, box-projects world-metre UVs, appends it."""
        if bevel > 0:
            lim = math.radians(BEVEL_MIN_DEG)
            edges = [e for e in piece.edges if e.is_manifold and e.calc_face_angle(0.0) > lim]
            if edges:
                bmesh.ops.bevel(piece, geom=edges, offset=bevel, offset_type='OFFSET', segments=segs,
                                profile=0.5, affect='EDGES', clamp_overlap=True)
        # Triangulate first: bevel corner patches can be non-planar, and the UV projection axis must
        # match each final triangle's own normal.
        bmesh.ops.triangulate(piece, faces=piece.faces[:], quad_method='BEAUTY', ngon_method='BEAUTY')
        piece.normal_update()
        ou, ov = rng.random(2) * 4.0
        wear = float(rng.random())
        vmap = {v: self.bm.verts.new(v.co) for v in piece.verts}
        for f in piece.faces:
            nf = self.bm.faces.new([vmap[v] for v in f.verts])
            n = f.normal
            ax = max(range(3), key=lambda i: abs(n[i]))
            sg = 1.0 if n[ax] >= 0 else -1.0
            for loop, src in zip(nf.loops, f.verts):
                p = src.co
                if ax == 0:
                    u, v = sg * p.y, p.z
                elif ax == 1:
                    u, v = -sg * p.x, p.z
                else:
                    u, v = p.x, sg * p.y
                loop[self.uv].uv = (u / self.tile + ou, v / self.tile + ov)
            nf[self.ao] = ao
            nf[self.wear] = wear
        piece.free()

    def export(self, path):
        bm = self.bm
        if not bm.faces:
            return None
        me = bpy.data.meshes.new(self.id)
        bm.to_mesh(me)
        me.shade_smooth()
        me.set_sharp_from_angle(angle=math.radians(SMOOTH_DEG))
        nl, npoly = len(me.loops), len(me.polygons)
        vi = np.empty(nl, np.int32)
        me.loops.foreach_get('vertex_index', vi)
        co = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get('co', co)
        co = co.reshape(-1, 3)
        cn = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get('vector', cn)
        cn = cn.reshape(-1, 3)
        uv = np.empty(nl * 2, np.float32)
        me.uv_layers['UVMap'].uv.foreach_get('vector', uv)
        uv = uv.reshape(-1, 2)
        ls = np.empty(npoly, np.int32)
        me.polygons.foreach_get('loop_start', ls)
        lt = np.empty(npoly, np.int32)
        me.polygons.foreach_get('loop_total', lt)
        assert (lt == 3).all(), f'{self.id}: pieces must be triangulated'
        ao = np.empty(npoly, np.float32)
        me.attributes['ao'].data.foreach_get('value', ao)
        wear = np.empty(npoly, np.float32)
        me.attributes['wear'].data.foreach_get('value', wear)
        bpy.data.meshes.remove(me)

        tri = ls[:, None] + np.arange(3)[None, :]
        p = co[vi[tri]]
        fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area2 = np.linalg.norm(fn, axis=1)
        keep = area2 > 1e-9
        tri, fn, area2, faces = tri[keep], fn[keep], area2[keep], np.nonzero(keep)[0]
        fn /= area2[:, None]
        nrm = cn[tri]
        ln = np.linalg.norm(nrm, axis=2, keepdims=True)
        nrm = np.where(ln > 1e-6, nrm / np.maximum(ln, 1e-12), fn[:, None, :])
        rows = np.empty((len(tri), 3, 12), np.float32)
        rows[:, :, 0:3] = co[vi[tri]]
        rows[:, :, 3:6] = nrm
        rows[:, :, 6:8] = uv[tri]
        rows[:, :, 8] = self.style
        rows[:, :, 9] = np.clip(ao[faces], 0, 1)[:, None]
        rows[:, :, 10] = np.clip(wear[faces], 0, 1)[:, None]
        rows[:, :, 11] = 1.0
        flat = rows.reshape(-1, 12)
        uniq, first, inv = np.unique(flat, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)            # keep first-occurrence order (vertex-cache friendly)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        verts = uniq[order]
        idx = rank[inv.reshape(-1)].astype('<u4')
        nv, nt = len(verts), len(idx) // 3
        with open(path, 'wb') as fh:
            fh.write(struct.pack('<4sIII', b'HMSH', 1, nv, nt))
            fh.write(verts.astype('<f4').tobytes())
            fh.write(idx.tobytes())
        return dict(nv=int(nv), nt=int(nt), bounds=dict(min=verts[:, :3].min(0).round(5).tolist(), max=verts[:, :3].max(0).round(5).tolist()))


# ───────────────────────────── builder ─────────────────────────────

class Builder:
    def __init__(self, priors, pal):
        self.p, self.pal = priors, pal
        self.solids = priors['solids']
        self.by_id = {s['id']: s for s in self.solids}
        self.moving = {it['solidId']: it for it in priors.get('interactables', [])
                       if it.get('kind') in MOVING_KINDS and it.get('solidId') in self.by_id}
        self.ledges = priors.get('ledges', [])
        self.floor_z = float(priors.get('spawn', {}).get('z', 0.0))
        self.groups = {}

    # ── groups ──
    def group(self, material, cutaway=False, solid=None):
        it = self.moving.get(solid['id']) if solid else None
        key = ('prop', it['id']) if it else ('static', material, bool(cutaway))
        if key not in self.groups:
            tile = POLYHAVEN.get(material, (None, DEFAULT_TILE))[1]
            style = self.pal.get(material, self.pal['default'])['style']
            if it:
                self.groups[key] = Group(f'prop_{it["id"]}', material, tile, style, False, solid['id'], it['id'])
            else:
                gid = f'dungeon_{"cutaway" if cutaway else "static"}_{material}'
                self.groups[key] = Group(gid, material, tile, style, bool(cutaway))
        return self.groups[key]

    @staticmethod
    def box(s):
        return [list(map(float, s['min'])), list(map(float, s['max']))]

    # ── spatial queries ──
    def is_air(self, p, exclude=None, extra=()):
        """Visible empty space: inside a room or a cutaway solid, and not inside any other static solid."""
        if not (any(inside((r['bounds']['min'], r['bounds']['max']), p) for r in self.p['rooms'])
                or any(s['cutaway'] and s is not exclude and inside((s['min'], s['max']), p) for s in self.solids)):
            return False
        for s in self.solids:
            if s is exclude or s['cutaway'] or s['id'] in self.moving:
                continue
            if inside((s['min'], s['max']), p, eps=-1e-6):
                return False
        return not any(inside(b, p, eps=-1e-6) for b in extra)

    def face_exposed(self, s, box, axis, sign, extra=()):
        a, b = PLANE[axis]
        w = box[1][axis] + 0.05 if sign > 0 else box[0][axis] - 0.05
        for fu in (0.15, 0.5, 0.85):
            for fv in (0.15, 0.5, 0.85):
                u = box[0][a] + fu * (box[1][a] - box[0][a])
                v = box[0][b] + fv * (box[1][b] - box[0][b])
                if self.is_air(point3(axis, w, u, v), s, extra):
                    return True
        return False

    def face_holes(self, s, box, axis, sign):
        """Face-plane rects covered by static solids resting against this face (no hidden stones there)."""
        a, b = PLANE[axis]
        plane = box[1][axis] if sign > 0 else box[0][axis]
        holes = []
        for o in self.solids:
            if o is s or o['cutaway']:
                continue
            touch = abs(o['min'][axis] - plane) < EPS if sign > 0 else abs(o['max'][axis] - plane) < EPS
            if not touch:
                continue
            if overlap_1d(box[0][a], box[1][a], o['min'][a], o['max'][a]) <= EPS or \
               overlap_1d(box[0][b], box[1][b], o['min'][b], o['max'][b]) <= EPS:
                continue
            m = PLATE_FRAME if self.moving.get(o['id'], {}).get('kind') == 'pressure_plate' else 0.0
            if o['id'] in self.moving and m == 0.0:
                continue
            holes.append((o['min'][a] - m, o['max'][a] + m, o['min'][b] - m, o['max'][b] + m))
        return holes

    # ── masonry ──
    def masonry(self, g, rng, box, axis, sign, rect, holes, course, lens, depth, bevel, gap,
                inset=0.0, jitter=0.0, segs=1, chip=0.0, face=None):
        """Courses of beveled stones on one face; outer faces at plane − inset (never beyond the AABB). Stones on
        vertical faces may get spalled corners (probability chip), only inside `face` (default rect: the whole dressed
        face rect when rect is one band of it)."""
        a0, a1, b0, b1 = rect
        if a1 - a0 < 0.05 or b1 - b0 < 0.05:
            return
        plane = box[1][axis] if sign > 0 else box[0][axis]
        rows = max(1, round((b1 - b0) / course))
        rh = (b1 - b0) / rows
        for r in range(rows):
            rb0, rb1 = b0 + r * rh, b0 + (r + 1) * rh
            cuts = [a0]
            x = a0 + rng.uniform(0.35, 1.0) * lens[1]
            while x < a1 - 0.25:
                cuts.append(x)
                x += rng.uniform(*lens)
            cuts.append(a1)
            for c0, c1 in zip(cuts, cuts[1:]):
                # Joints only between stones: the rect's outer edges stay exactly on the solid's faces.
                q0 = (c0 + gap * (c0 > a0), c1 - gap * (c1 < a1), rb0 + gap * (r > 0), rb1 - gap * (r < rows - 1))
                for q in clip_rects(q0, holes):
                    ins = inset + jitter * rng.random()
                    w0, w1 = (plane - depth, plane - ins) if sign > 0 else (plane + ins, plane + depth)
                    bev = min(bevel, 0.3 * min(q[1] - q[0], q[3] - q[2], depth - ins))
                    g.add(bm_chipped_stone(axis, w0, w1, sign > 0, q, face or rect, rng, bev,
                                           chip if axis != 2 else 0.0), rng, bevel=bev, segs=segs)

    def dress_solid(self, s, material, box=None, faces=None, extra=(), allow_up=False, rng=None):
        """Generic dressing: masonry skin on exposed faces + a recessed core box. Returns dressed faces."""
        box = box or self.box(s)
        rng = rng or seeded('dress:' + s['id'])
        g = self.group(material, s['cutaway'], s)
        if faces is None:
            faces = []
            for axis in range(3):
                for sign in (-1, 1):
                    if axis == 2 and sign > 0 and not allow_up:
                        continue
                    if self.face_exposed(s, box, axis, sign, extra):
                        faces.append((axis, sign))
        depth = {}
        for axis, sign in faces:
            if axis == 2:
                depth[(axis, sign)] = SOFFIT['depth']
            elif self.is_back_wall(s, box, axis, sign):
                depth[(axis, sign)] = BAY['depth']
            else:
                depth[(axis, sign)] = ASHLAR['depth']
        cut = None
        for axis, sign in faces:
            a, b = PLANE[axis]
            lo, hi = {a: box[0][a], b: box[0][b]}, {a: box[1][a], b: box[1][b]}
            for (ax2, sg2), d2 in depth.items():   # corner ownership: X faces > Y faces > Z faces
                if ax2 in (a, b) and ax2 < axis:
                    if sg2 > 0:
                        hi[ax2] -= d2
                    else:
                        lo[ax2] += d2
            rect = (lo[a], hi[a], lo[b], hi[b])
            holes = self.face_holes(s, box, axis, sign)
            d = depth[(axis, sign)]
            if axis == 2:
                self.masonry(g, rng, box, axis, sign, rect, holes, SOFFIT['course'], SOFFIT['lens'], d,
                             SOFFIT['bevel'], SOFFIT['gap'])
                continue
            if d == BAY['depth']:
                bay_holes, cut = self.wall_bays(g, rng, s, box, axis, rect)
                holes = holes + bay_holes
            self.masonry(g, rng, box, axis, sign, rect, holes, ASHLAR['course'], ASHLAR['lens'], d,
                         ASHLAR['bevel'], ASHLAR['gap'], jitter=0.006, chip=ASHLAR['chip'])
        self.core(g, rng, box, depth, cut)
        return faces

    def core(self, g, rng, box, depth, cut=None):
        """Recessed core box behind the dressed skins. cut = (axis, face rect, w_back): that rect of the core's
        −axis face is recessed back to w_back (the high window opening)."""
        mn, mx = [list(box[0]), list(box[1])]
        for (axis, sign), d in depth.items():
            if sign > 0:
                mx[axis] -= d - CORE_OVERLAP
            else:
                mn[axis] += d - CORE_OVERLAP
        if not all(mx[i] - mn[i] > 1e-3 for i in range(3)):
            return
        if cut is None:
            g.add(bm_box(mn, mx), rng, ao=0.45)
            return
        axis, hole, w_back = cut
        a, b = PLANE[axis]
        for q in clip_rects((mn[a], mx[a], mn[b], mx[b]), [hole]):
            g.add(bm_box(point3(axis, mn[axis], q[0], q[2]), point3(axis, mx[axis], q[1], q[3])), rng, ao=0.45)
        g.add(bm_box(point3(axis, w_back, hole[0], hole[2]), point3(axis, mx[axis], hole[1], hole[3])), rng, ao=0.3)

    def is_back_wall(self, s, box, axis, sign):
        """A long, thick, camera-facing (−Y) wall face that is not cut away: it gets recessed bays."""
        return (axis == 1 and sign < 0 and not s['cutaway'] and box[1][1] - box[0][1] >= BAY['depth'] + 0.07
                and box[1][0] - box[0][0] >= 3.0)

    def wall_bays(self, g, rng, s, box, axis, rect):
        """Recessed four-centred blind-arch bays (pilaster jambs, voussoir surround, inset spandrel fill, stone sill)
        in every free span of a camera-facing back wall face, between the solids resting against it and clear of
        its torches (their sconces must hit solid masonry). Low solids (a terrace) only raise the sill. Spans wider
        than BAY max_span become twin bays. The widest bay clear of every torch also gets the high barred window.
        Returns (face rects without masonry, core cut of the window or None)."""
        a = PLANE[axis][0]
        plane, fz, top = box[0][axis], self.floor_z, rect[3]
        busy, low = [], []
        for o in self.solids:
            if o is s or o['cutaway'] or o['id'] in self.moving:
                continue
            if not (o['max'][axis] >= plane - 0.01 and o['min'][axis] <= plane + 0.01) or \
               overlap_1d(o['min'][a], o['max'][a], rect[0], rect[1]) <= 0:
                continue
            if o['max'][2] <= fz + BAY['low']:
                low.append(o)
            elif overlap_1d(o['min'][2], o['max'][2], fz + 0.3, top) > 0:
                busy.append((o['min'][a] - BAY['margin'], o['max'][a] + BAY['margin']))
        torches = [t['pos'][a] for t in self.p.get('torches', [])
                   if abs(t['pos'][axis] - plane) < 0.9 and rect[0] <= t['pos'][a] <= rect[1]]
        busy += [(x - BAY['torch_clear'], x + BAY['torch_clear']) for x in torches]
        spans, cur = [], rect[0] + BAY['edge']
        for b0, b1 in sorted(busy):
            if b0 > cur:
                spans.append((cur, b0))
            cur = max(cur, b1)
        if rect[1] - BAY['edge'] > cur:
            spans.append((cur, rect[1] - BAY['edge']))
        bays = []
        for f0, f1 in spans:
            n = max(1, math.ceil((f1 - f0) / BAY['max_span']))
            for k in range(n):
                u0, u1 = f0 + (f1 - f0) * k / n, f0 + (f1 - f0) * (k + 1) / n
                if u1 - u0 >= BAY['min_span']:
                    bays.append((u0 + BAY['pier'], u1 - BAY['pier']))
        geo = []
        for u0, u1 in bays:
            cx, ho = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
            hw = ho - BAY['pilaster']
            lo_top = max([o['max'][2] for o in low if overlap_1d(o['min'][a], o['max'][a], u0, u1) > 0], default=fz)
            zb = max(fz + 0.35, lo_top + 0.25)
            rise = min(0.8 * hw, 1.0)
            zs = top - BAY['apex_below_top'] - rise
            if zs - zb >= 0.6:
                geo.append((cx, ho, hw, zb, rise, zs))
        fits = [b for b in geo if self.window_fits(b, torches)]
        win = max(fits, key=lambda b: b[1]) if fits else None
        holes, cut = [], None
        w0, w1 = plane, plane + BAY['depth']
        for cx, ho, hw, zb, rise, zs in geo:
            ring = BAY['ring']
            intra = [(cx + u, zs + z) for u, z in four_centered_arch(hw, rise)]
            extra = [(cx + u, zs + z) for u, z in four_centered_arch(ho, rise + 1.15 * ring)]
            ztop = zs + rise + 1.15 * ring + 0.08
            voussoirs(g, rng, intra, extra, axis, w0, w1)
            g.add(bm_prism(extra + [(cx + ho, ztop), (cx - ho, ztop)], axis, w0 + BAY['head_inset'], w1), rng,
                  bevel=0.012, segs=1, ao=0.8)
            for p0, p1 in ((cx - ho, cx - hw), (cx + hw, cx + ho)):        # pilaster jambs
                g.add(bm_box(point3(axis, w0, p0, zb), point3(axis, w1, p1, zs)), rng, bevel=0.02, segs=2)
            so = BAY['sill_over']
            g.add(bm_box(point3(axis, w0, cx - ho - so, zb - BAY['sill_h']), point3(axis, w1, cx + ho + so, zb)), rng,
                  bevel=0.02, segs=2)
            holes += [(cx - ho, cx + ho, zb, ztop), (cx - ho - so, cx + ho + so, zb - BAY['sill_h'], zb)]
            if win is not None and cx == win[0]:
                cut = self.window(g, rng, axis, plane, cx)
        if win is None:
            print(f'[build_priors] {s["id"]}: no bay fits the high window', flush=True)
        return holes, cut

    def window_fits(self, bay, torches):
        """The high window (frame included) fits under this bay's arch, above its sill, and keeps WINDOW clear
        metres from every torch (its iron must stay out of the sconce anchor checks)."""
        cx, _, hw, zb, rise, zs = bay
        if any(abs(cx - x) < WINDOW['clear'] for x in torches) or zb > self.floor_z + WINDOW['z0'] - 0.3:
            return False
        need = WINDOW['hw'] + WINDOW['frame'] + 0.05
        dz = self.floor_z + WINDOW['z1'] + WINDOW['frame'] - zs
        s_arr, z_arr = arch_profile(hw, rise)
        return hw >= need and (dz <= 0 or (dz < rise and np.interp(dz, z_arr[::-1], s_arr[::-1]) >= need))

    def window(self, g, rng, axis, plane, cx):
        """High barred prison window in a bay: pointed stone frame (head, jambs, sill) standing proud of the bay's
        recessed core, a forged-iron grate of octagonal bars set into it, and the core cut back behind the opening.
        Returns the core cut (axis, face rect, w_back)."""
        W, a = WINDOW, PLANE[axis][0]
        hw, ho = W['hw'], W['hw'] + W['frame']
        zw0, za = self.floor_z + W['z0'], self.floor_z + W['z1']
        rise = min(0.9 * hw, za - zw0 - 0.3)
        zs = za - rise
        f0, f1 = plane + W['front'], plane + W['depth'] + 0.02
        arch = [(cx + u, zs + z) for u, z in four_centered_arch(hw, rise)]
        g.add(bm_prism([(cx - ho, zs)] + arch + [(cx + ho, zs), (cx + ho, za + W['frame']), (cx - ho, za + W['frame'])],
                       axis, f0, f1), rng, bevel=0.012, segs=2)
        for p0, p1 in ((cx - ho, cx - hw), (cx + hw, cx + ho)):
            g.add(bm_box(point3(axis, f0, p0, zw0), point3(axis, f1, p1, zs)), rng, bevel=0.012, segs=2)
        g.add(bm_box(point3(axis, f0 - 0.04, cx - ho - 0.05, zw0 - 0.1), point3(axis, f1, cx + ho + 0.05, zw0)), rng,
              bevel=0.015, segs=2)
        iron = self.group(IRON, False)
        # Bars hug the back pane: the pane strips they hide in the 2D plate (PBR fallback) and the plate's own painted
        # bars only part by gap·tan(tilt), ~1 cm at ±25°, instead of opening brown stripes beside every bar.
        by, r = plane + W['depth'] - W['bar_gap'], W['bar_r']
        s_arr, z_arr = arch_profile(hw, rise)
        for f in (-0.6, -0.2, 0.2, 0.6):
            bx = cx + f * hw
            zt = zs + float(np.interp(abs(f) * hw, s_arr, z_arr)) + 0.03
            iron.add(bm_loft([[point3(axis, w, u, z) for u, w in ngon(bx, by, r)] for z in (zw0 - 0.03, zt)]), rng)
        for k in (1, 2):
            zc = zw0 + (zs - zw0) * k / 3
            iron.add(bm_prism(ngon(by, zc, r), a, cx - hw - 0.03, cx + hw + 0.03), rng)
        return axis, (cx - hw, cx + hw, zw0, za), plane + W['depth']

    # ── per-material builders ──
    def build_floor(self, s):
        box = self.box(s)
        rng = seeded('floor:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        top = box[1][2]
        height = box[1][2] - box[0][2]
        vfaces = [(ax, sg) for ax in (0, 1) for sg in (-1, 1)
                  if height >= DRESS_MIN_HEIGHT and self.face_exposed(s, box, ax, sg)]
        depth = {f: ASHLAR['depth'] for f in vfaces}
        if self.face_exposed(s, box, 2, 1):
            lo, hi = [box[0][0], box[0][1]], [box[1][0], box[1][1]]
            for ax, sg in vfaces:
                if sg > 0:
                    hi[ax] -= ASHLAR['depth']
                else:
                    lo[ax] += ASHLAR['depth']
            self.masonry(g, rng, box, 2, 1, (lo[0], hi[0], lo[1], hi[1]), self.face_holes(s, box, 2, 1),
                         FLAG['course'], FLAG['lens'], FLAG['depth'], FLAG['bevel'], FLAG['gap'])
            depth[(2, 1)] = FLAG['depth']
            self.plate_frames(s, rng)
        for ax, sg in vfaces:
            a, b = PLANE[ax]
            lo, hi = {a: box[0][a], b: box[0][b]}, {a: box[1][a], b: box[1][b]}
            for ax2, sg2 in vfaces:
                if ax2 == a and ax2 < ax:
                    if sg2 > 0:
                        hi[a] -= ASHLAR['depth']
                    else:
                        lo[a] += ASHLAR['depth']
            holes = self.face_holes(s, box, ax, sg)
            ledge = ax == 0 and any(l.get('solidId') == s['id'] and int(l.get('normalX', 0)) == sg
                                    and abs(float(l['z']) - top) < EPS for l in self.ledges)
            if ledge:   # grip edge: monumental coping, stepped molding, recessed irregular courses below
                L, d, gap = LEDGE, ASHLAR['depth'], ASHLAR['gap']
                zc = top - L['coping_h']
                zm = zc - L['mold_h']
                face = (lo[a], hi[a], lo[b], hi[b])
                self.masonry(g, rng, box, ax, sg, (lo[a], hi[a], lo[b], zm), holes, L['lower_course'],
                             L['lower_lens'], d, ASHLAR['bevel'], gap, inset=L['lower_inset'],
                             jitter=L['lower_jitter'], chip=ASHLAR['chip'], face=face)
                self.masonry(g, rng, box, ax, sg, (lo[a], hi[a], zm, zc), holes, L['mold_h'], L['mold_lens'], d,
                             L['mold_bevel'], gap, inset=L['mold_inset'], segs=2)
                self.masonry(g, rng, box, ax, sg, (lo[a], hi[a], zc, top), holes, L['coping_h'], L['coping_lens'], d,
                             L['coping_bevel'], gap, segs=3, chip=ASHLAR['chip'], face=face)
            else:
                self.masonry(g, rng, box, ax, sg, (lo[a], hi[a], lo[b], hi[b]), holes,
                             ASHLAR['course'], ASHLAR['lens'], ASHLAR['depth'], ASHLAR['bevel'], ASHLAR['gap'],
                             jitter=0.006, chip=ASHLAR['chip'])
        self.core(g, rng, box, depth)

    def plate_frames(self, floor, rng):
        """Flush stone frame around every pressure plate resting on this floor top."""
        top = floor['max'][2]
        g = self.group(floor['material'], floor['cutaway'])
        for sid, it in self.moving.items():
            o = self.by_id[sid]
            if it['kind'] != 'pressure_plate' or abs(o['min'][2] - top) > EPS:
                continue
            if overlap_1d(o['min'][0], o['max'][0], floor['min'][0], floor['max'][0]) <= 0 or \
               overlap_1d(o['min'][1], o['max'][1], floor['min'][1], floor['max'][1]) <= 0:
                continue
            x0, y0, x1, y1 = o['min'][0], o['min'][1], o['max'][0], o['max'][1]
            c, m, z0 = 0.006, PLATE_FRAME, top - 0.08
            for mn, mx in (((x0 - m, y0 - m), (x1 + m, y0 - c)), ((x0 - m, y1 + c), (x1 + m, y1 + m)),
                           ((x0 - m, y0 - c), (x0 - c, y1 + c)), ((x1 + c, y0 - c), (x1 + m, y1 + c))):
                g.add(bm_box((mn[0], mn[1], z0), (mx[0], mx[1], top)), rng, bevel=0.01, segs=2)

    def spandrel_opening(self, s):
        """(span axis, lo, hi) of the doorway under a wall that rests on jambs at both ends, else None."""
        t = 0 if s['max'][0] - s['min'][0] <= s['max'][1] - s['min'][1] else 1
        sp = 1 - t
        jambs = [o for o in self.solids if o is not s and abs(o['max'][2] - s['min'][2]) < EPS
                 and overlap_1d(o['min'][t], o['max'][t], s['min'][t], s['max'][t]) > 0.8 * (s['max'][t] - s['min'][t])
                 and o['min'][sp] >= s['min'][sp] - EPS and o['max'][sp] <= s['max'][sp] + EPS
                 and o['id'] not in self.moving]
        lo_j = [o for o in jambs if abs(o['min'][sp] - s['min'][sp]) < EPS]
        hi_j = [o for o in jambs if abs(o['max'][sp] - s['max'][sp]) < EPS]
        if not lo_j or not hi_j:
            return None
        lo, hi = max(o['max'][sp] for o in lo_j), min(o['min'][sp] for o in hi_j)
        return (t, lo, hi) if hi - lo > 0.6 else None

    def build_arch(self, s, t, o_lo, o_hi):
        """Spandrel with a four-centred pointed arch: voussoir ring, alfiz frame, recessed fill."""
        box = self.box(s)
        rng = seeded('arch:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        sp = 1 - t
        zs, z1 = box[0][2], box[1][2]
        s0, s1 = box[0][sp], box[1][sp]
        sc, h = 0.5 * (o_lo + o_hi), 0.5 * (o_hi - o_lo)
        ring_t = min(0.26, sc - h - s0, s1 - sc - h)
        rise = min(1.15 * h, (z1 - zs) - 1.15 * ring_t - 0.2)
        if ring_t < 0.08 or rise < 0.4 * h:
            return False
        t0, t1 = box[0][t], box[1][t]
        recess = 0.04

        intra = [(sc + u, zs + z) for u, z in four_centered_arch(h, rise)]
        extra = [(sc + u, zs + z) for u, z in four_centered_arch(h + ring_t, rise + 1.15 * ring_t)]
        core = [(s0, zs)] + extra + [(s1, zs), (s1, z1), (s0, z1)]
        g.add(bm_prism(core, t, t0 + recess, t1 - recess), rng, ao=0.8)
        voussoirs(g, rng, intra, extra, t, t0, t1)
        apex_e = zs + rise + 1.15 * ring_t
        bar0, bar1 = apex_e + 0.06, apex_e + 0.16
        if bar1 <= z1 - 0.03:
            e0, e1 = sc - h - ring_t - 0.18, sc + h + ring_t + 0.18
            for w0, w1 in ((t0, t0 + recess), (t1 - recess, t1)):
                for u0, u1, v0, v1 in ((e0, e0 + 0.1, zs, bar1), (e1 - 0.1, e1, zs, bar1), (e0, e1, bar0, bar1)):
                    if u0 < s0 or u1 > s1:
                        continue
                    g.add(bm_box(point3(t, w0, u0, v0), point3(t, w1, u1, v1)), rng, bevel=0.012, segs=2)
        return True

    def build_wall(self, s):
        op = self.spandrel_opening(s)
        if op and self.build_arch(s, *op):
            return
        if self.is_ceiling(s):
            self.build_ceiling(s)
            return
        self.dress_solid(s, s['material'])

    def is_ceiling(self, s):
        """A thin, wide stone slab high above the floor whose underside is visible."""
        (x0, y0, z0), (x1, y1, z1) = self.box(s)
        return (s['material'] == 'stone_wall' and not s['cutaway'] and z1 - z0 <= 0.8 and x1 - x0 >= 4.0
                and y1 - y0 >= 3.0 and z0 >= self.floor_z + 3.0 and self.face_exposed(s, self.box(s), 2, -1))

    def build_ceiling(self, s):
        """Vaulted ceiling inside the slab: transverse ribs (soffit flush with min z) over every column resting
        against it, more ribs so no bay exceeds VAULT bay_max, shallow segmental barrel vaults spanning between them
        (open toward the camera, so the cut front shows each arch), and the rest of the slab as a backing cap.
        Walls resting on the slab across its full depth (lintel, gate header, spandrels) end the bays."""
        box = self.box(s)
        rng = seeded('ceiling:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        (x0, y0, z0), (x1, y1, z1) = box
        V = VAULT
        zt, hr = z0 + V['h'], 0.5 * V['rib']
        full, centres = [], []
        for h in self.face_holes(s, box, 2, -1):
            h0, h1 = max(h[0], x0), min(h[1], x1)
            if h1 - h0 <= EPS:
                continue
            if h[3] - h[2] >= 0.9 * (y1 - y0):
                full.append((h0, h1))
            else:
                centres.append(0.5 * (h[0] + h[1]))
        free, cur = [], x0
        for h0, h1 in sorted(full):
            if h0 > cur:
                free.append((cur, h0))
            cur = max(cur, h1)
        if x1 > cur:
            free.append((cur, x1))
        # a wall standing against the slab's +Y edge closes each vault there (else its lunette opens onto the void)
        back = any(o is not s and not o['cutaway'] and abs(o['min'][1] - y1) < EPS and o['min'][2] < z0 <= o['max'][2] + EPS
                   and overlap_1d(o['min'][0], o['max'][0], x0, x1) > 0 for o in self.solids)
        for f0, f1 in free:
            if f1 - f0 < V['rib'] + 0.3:
                g.add(bm_box((f0, y0, z0), (f1, y1, zt)), rng)
                continue
            cs = sorted(c for c in centres if f0 + V['rib'] < c < f1 - V['rib'])
            stops = [f0] + cs + [f1]
            for p, q in zip(stops, stops[1:]):
                n = max(1, math.ceil((q - p) / V['bay_max']))
                cs += [p + (q - p) * k / n for k in range(1, n)]
            # wall ribs flush with the interval ends, transverse ribs centred on the columns and the subdivisions
            ribs = sorted([(f0, f0 + hr), (f1 - hr, f1)] + [(c - hr, c + hr) for c in cs])
            for r0, r1 in ribs:
                g.add(bm_box((r0, y0, z0), (r1, y1, zt)), rng, bevel=0.03, segs=2)
            for (_, p), (q, _) in zip(ribs, ribs[1:]):
                self.vault_bay(g, rng, p, q, y0, y1, z0, zt, back)
        for h0, h1 in full:    # hidden filler over the walls that end the bays
            g.add(bm_box((h0, y0, z0), (h1, y1, zt)), rng, ao=0.6)
        self.dress_solid(s, s['material'], box=[[x0, y0, zt], [x1, y1, z1]], extra=([[x0, y0, z0], [x1, y1, zt]],),
                         rng=rng)

    @staticmethod
    def vault_bay(g, rng, p, q, y0, y1, z0, zt, back):
        """Segmental barrel vault between ribs at x = p and q, extruded along y; its soffit rises from z0 + spring
        at the ribs to z0 + spring + rise at the crown, solid up to zt. back: a thin tympanum closes it at y1."""
        V, span = VAULT, q - p
        zs = z0 + V['spring']
        rise = min(V['rise'], 0.45 * span, zt - zs - 0.015)
        if span < 0.3 or rise <= 0.01:
            g.add(bm_box((p, y0, z0), (q, y1, zt)), rng)
            return
        R = (0.25 * span * span + rise * rise) / (2 * rise)
        cx, cz, half = 0.5 * (p + q), zs + rise - R, math.asin(min(1.0, 0.5 * span / R))
        arc = [(cx + R * math.sin(t), cz + R * math.cos(t)) for t in np.linspace(-half, half, V['segs'] + 1)]
        arc[0], arc[-1] = (p, zs), (q, zs)
        g.add(bm_prism(arc + [(q, zt), (p, zt)], 1, y0, y1), rng, bevel=0.015, segs=1, ao=0.85)
        if back:
            g.add(bm_prism([(p, z0), (q, z0)] + arc[::-1], 1, y1 - 0.03, y1), rng, ao=0.7)

    def build_pillar(self, s):
        box = self.box(s)
        rng = seeded('pillar:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        (x0, y0, z0), (x1, y1, z1) = box
        hx, hy, hz = 0.5 * (x1 - x0), 0.5 * (y1 - y0), z1 - z0
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        under_arch = any(abs(o['min'][2] - z1) < EPS and o['material'] == 'stone_wall' and self.spandrel_opening(o)
                         and overlap_1d(o['min'][0], o['max'][0], x0, x1) > 0 and overlap_1d(o['min'][1], o['max'][1], y0, y1) > 0
                         for o in self.solids)
        if hz >= 4.0 and max(hx, hy) <= 0.45 and not under_arch:
            r = min(hx, hy)
            g.add(bm_box((x0, y0, z0), (x1, y1, z0 + 0.26)), rng, bevel=0.025, segs=2)
            g.add(bm_prism(ngon(cx, cy, r - 0.01), 2, z0 + 0.26, z0 + 0.40), rng, bevel=0.04, segs=3)
            R, flutes, nseg = r - 0.06, 16, 96
            shaft = [(cx + (R - 0.018 * (0.5 + 0.5 * math.cos(flutes * th))) * math.cos(th),
                      cy + (R - 0.018 * (0.5 + 0.5 * math.cos(flutes * th))) * math.sin(th))
                     for th in (2 * math.pi * i / nseg for i in range(nseg))]
            g.add(bm_prism(shaft, 2, z0 + 0.40, z1 - 0.62), rng)
            g.add(bm_prism(ngon(cx, cy, R + 0.02), 2, z1 - 0.62, z1 - 0.54), rng, bevel=0.02, segs=2)
            for ins, za, zb in ((0.10, z1 - 0.54, z1 - 0.40), (0.05, z1 - 0.40, z1 - 0.24), (0.0, z1 - 0.24, z1)):
                g.add(bm_box((x0 + ins, y0 + ins, za), (x1 - ins, y1 - ins, zb)), rng, bevel=0.025, segs=2)
        elif not under_arch and max(x1 - x0, y1 - y0) >= 1.0 and hz < 4.0:
            self.build_portal(s, g, rng)
        else:  # ashlar pier with plinth and impost
            exposed = {(ax, sg): self.face_exposed(s, box, ax, sg) for ax in (0, 1) for sg in (-1, 1)}
            ins = [[0.03 if exposed[(ax, -1)] else 0.0 for ax in (0, 1)], [0.03 if exposed[(ax, 1)] else 0.0 for ax in (0, 1)]]
            g.add(bm_box((x0, y0, z0), (x1, y1, z0 + 0.3)), rng, bevel=0.03, segs=2)
            zi = z1 - 0.24
            rows = max(1, round((zi - z0 - 0.3) / 0.45))
            rh = (zi - z0 - 0.3) / rows
            for r in range(rows):
                za, zb = z0 + 0.3 + r * rh + 0.004, z0 + 0.3 + (r + 1) * rh - 0.004
                g.add(bm_box((x0 + ins[0][0], y0 + ins[0][1], za), (x1 - ins[1][0], y1 - ins[1][1], zb)), rng, bevel=0.014)
            g.add(bm_box((x0, y0, zi), (x1, y1, z1)), rng, bevel=0.03, segs=2)

    def build_portal(self, s, g, rng):
        """Pointed portal frame (extruded along its thin axis) with a studded timber door inside."""
        box = self.box(s)
        t = 0 if box[1][0] - box[0][0] < box[1][1] - box[0][1] else 1
        sp = 1 - t
        u0, u1, z0, z1 = box[0][sp], box[1][sp], box[0][2], box[1][2]
        post = min(0.28, 0.2 * (u1 - u0))
        o0, o1 = u0 + post, u1 - post
        hw = 0.5 * (o1 - o0)
        rise = min(1.1 * hw, 0.6 * (z1 - z0) - 0.3, z1 - z0 - 0.3 - 0.5)
        zs = z1 - 0.28 - rise
        arch = [(0.5 * (o0 + o1) + u, zs + z) for u, z in four_centered_arch(hw, rise)]
        frame = [(u0, z0), (o0, z0)] + arch + [(o1, z0), (u1, z0), (u1, z1), (u0, z1)]
        g.add(bm_prism(frame, t, box[0][t], box[1][t]), rng, bevel=0.03, segs=2)
        # Door leaf near the wall side of the frame (the side touching another solid).
        back = 1 if any(abs(o['min'][t] - box[1][t]) < EPS for o in self.solids if o is not s) else -1
        wall = box[1][t] if back > 0 else box[0][t]
        d0, d1 = sorted((wall - back * 0.12, wall - back * 0.04))
        leaf = [(o0 + 0.01, z0)] + [(u, z) for u, z in arch[1:-1]] + [(o1 - 0.01, z0)]
        leaf = [(min(max(u, o0 + 0.01), o1 - 0.01), max(z - 0.01, z0)) for u, z in leaf]
        wood = self.group('wood_lintel', s['cutaway'])
        wood.add(bm_prism(leaf, t, d0, d1), rng, bevel=0.01)
        iron = self.group(IRON, s['cutaway'])
        b0, b1 = sorted((wall - back * 0.135, wall - back * 0.12))
        for zb in (z0 + 0.5, z0 + 0.5 + 0.4 * (zs - z0), zs - 0.15):
            iron.add(bm_box(point3(t, b0, o0 + 0.03, zb), point3(t, b1, o1 - 0.03, zb + 0.06)), rng, bevel=0.004)

    def build_lintel(self, s):
        """Chamfered timber joists flush with min z, spanning between stepped stone corbel shoulders at both ends
        (each tier steps outward as it rises, carrying the inset ashlar above), a recessed infill over the joists,
        iron straps; where a wall closes a joist end, stepped stone brackets seat the shoulders against it, below
        min z but far behind the walk plane."""
        box = self.box(s)
        rng = seeded('lintel:' + s['id'])
        L = LINTEL
        (x0, y0, z0), (x1, y1, z1) = box
        span = 1 if y1 - y0 >= x1 - x0 else 0   # joists run along the longer horizontal axis
        across = 1 - span
        a0, a1 = box[0][across], box[1][across]
        s0, s1 = box[0][span], box[1][span]
        cw = L['corbel_w'] if a1 - a0 >= 4 * L['corbel_w'] and z1 - z0 >= L['corbel_h'] + 0.5 else 0.0
        bd = min(0.42, 0.3 * (z1 - z0), L['corbel_h'] - 0.12 if cw else 1.0)
        zc = z0 + (L['corbel_h'] if cw else bd)          # top of the corbels + infill (else of the joists)
        j0, j1 = a0 + cw, a1 - cw
        n = max(1, round((j1 - j0) / 0.36))
        outer, gapj, strap = 0.022, 0.024, 0.01
        w = (j1 - j0 - 2 * outer - (n - 1) * gapj) / n
        wood = self.group(s['material'], s['cutaway'], s)
        iron = self.group(IRON, s['cutaway'])
        stone = self.group('stone_pillar', s['cutaway'])
        nstrap = max(1, int((s1 - s0) // 1.6))
        strap_pos = [s0 + (s1 - s0) * (k + 1) / (nstrap + 1) for k in range(nstrap)]

        def pt(acr, spn, z):
            p = [0.0, 0.0, z]
            p[across], p[span] = acr, spn
            return p

        for k in range(n):
            b0 = j0 + outer + k * (w + gapj)
            b1 = b0 + w
            wood.add(bm_box(pt(b0, s0, z0), pt(b1, s1, z0 + bd)), rng, bevel=0.05, segs=2)
            for sp_ in strap_pos:
                for side, (c0, c1) in ((-1, (b0 - strap, b0)), (1, (b1, b1 + strap))):
                    iron.add(bm_box(pt(c0, sp_ - 0.03, z0 + 0.03), pt(c1, sp_ + 0.03, z0 + bd)), rng, bevel=0.002)
                    edge = (k == 0 and side < 0) or (k == n - 1 and side > 0)
                    if edge and not cw:
                        h0, h1 = (c0 - 0.012, c0) if side < 0 else (c1, c1 + 0.012)
                        for zb in (z0 + 0.1, z0 + bd - 0.1):
                            iron.add(bm_box(pt(h0, sp_ - 0.015, zb - 0.015), pt(h1, sp_ + 0.015, zb + 0.015)), rng, bevel=0.004)
        if cw:
            tiers = L['tiers']
            for t, ins in enumerate(tiers):                 # stepped corbel shoulders, coursed along the span
                za, zb = z0 + (zc - z0) * t / len(tiers), z0 + (zc - z0) * (t + 1) / len(tiers)
                cuts = [s0]
                while cuts[-1] < s1 - 1.0:
                    cuts.append(cuts[-1] + rng.uniform(0.7, 1.2))
                cuts[-1] = s1
                for c0, c1 in zip(cuts, cuts[1:]):
                    q0, q1 = c0 + 0.002 * (c0 > s0), c1 - 0.002 * (c1 < s1)
                    for u0, u1 in ((a0 + ins, j0), (j1, a1 - ins)):
                        stone.add(bm_box(pt(u0, q0, za), pt(u1, q1, zb)), rng, bevel=0.025, segs=2)
            r = L['infill_recess']
            self.group('stone_wall', s['cutaway']).add(bm_box(pt(j0, s0 + r, z0 + bd), pt(j1, s1 - r, zc)), rng,
                                                       bevel=0.01, ao=0.7)
            self.lintel_brackets(s, span, across, stone, rng)
        ai = L['above_inset'] if cw else 0.0
        self.dress_solid(s, 'stone_wall', box=[pt(a0 + ai, s0, zc), pt(a1 - ai, s1, z1)],
                         extra=([pt(a0, s0, z0), pt(a1, s1, zc)],), rng=rng)

    def lintel_brackets(self, s, span, across, stone, rng):
        """Stepped stone brackets under both shoulders of a lintel, against every non-cutaway wall closing one of its
        joist ends: each tier deeper and wider than the one below, the top tier flush with the lintel's min z."""
        L = LINTEL
        a0, a1, z0 = s['min'][across], s['max'][across], s['min'][2]
        for face, inward in ((s['max'][span], -1), (s['min'][span], 1)):
            walled = any(o is not s and not o['cutaway'] and o['id'] not in self.moving
                         and abs((o['min'][span] if inward < 0 else o['max'][span]) - face) < EPS
                         and o['min'][2] < z0 < o['max'][2] and overlap_1d(o['min'][across], o['max'][across], a0, a1) > 0
                         for o in self.solids)
            if not walled:
                continue
            tiers = L['bracket']
            for t, (out, inn, dep) in enumerate(tiers):
                za = z0 - L['bracket_drop'] * (1 - t / len(tiers))
                zb = z0 - L['bracket_drop'] * (1 - (t + 1) / len(tiers))
                for e, sg in ((a0, 1), (a1, -1)):           # sg: direction from the lintel end into its span
                    u0, u1 = sorted((e - sg * out, e + sg * inn))
                    w0, w1 = sorted((face, face + inward * dep))
                    p0, p1 = [0.0, 0.0, za], [0.0, 0.0, zb]
                    p0[across], p0[span], p1[across], p1[span] = u0, w0, u1, w1
                    stone.add(bm_box(p0, p1), rng, bevel=0.02, segs=2)

    def build_gate(self, s):
        """Portcullis: two grilles of octagonal bars whose outer flats lie ON the solid's two contact
        faces (the thin horizontal axis), tied by full-depth rails and a top beam, so a player stopped
        by the collider touches iron at every height on either approach. Spiked feet, riveted rails."""
        box = self.box(s)
        rng = seeded('gate:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        t = 0 if box[1][0] - box[0][0] < box[1][1] - box[0][1] else 1   # collision (thickness) axis
        sp = 1 - t                                                      # span axis
        f0, f1 = box[0][t], box[1][t]                                   # contact faces from the priors
        u0, u1, z0, z1 = box[0][sp], box[1][sp], box[0][2], box[1][2]
        rb, spike, rail_h, beam_h = 0.028, 0.16, 0.06, 0.1
        rb = min(rb, 0.25 * (f1 - f0))
        flat = rb * math.cos(math.pi / 8)        # octagon centre→flat; flats face the axes (ngon default)
        nb = max(2, int(round((u1 - u0) / 0.28)) + 1)
        bars = [u0 + flat + (u1 - u0 - 2 * flat) * i / (nb - 1) for i in range(nb)]

        def pt(tv, uv, z):
            p = [0.0, 0.0, z]
            p[t], p[sp] = tv, uv
            return p

        def oct8(tcen, c, r, z):
            return [tuple(pt(a, b, z)) for a, b in ngon(tcen, c, r)]
        for tcen in (f0 + flat, f1 - flat):     # front and back grille, outer flats on the faces
            for c in bars:
                g.add(bm_loft([oct8(tcen, c, rb, z0 + spike), oct8(tcen, c, rb, z1 - beam_h)]), rng)
                g.add(bm_loft([oct8(tcen, c, rb, z0 + spike), oct8(tcen, c, rb, z0 + spike - 0.03)],
                              apex=pt(tcen, c, z0)), rng)
        rails = [z0 + spike, z0 + spike + 0.35 * (z1 - z0 - spike), z0 + spike + 0.68 * (z1 - z0 - spike)]
        for zr in rails:
            g.add(bm_box(pt(f0, u0, zr), pt(f1, u1, zr + rail_h)), rng, bevel=0.004)
            for c in bars:                      # rivet heads on the rail top, over each bar pair
                for tcen in (f0 + flat, f1 - flat):
                    g.add(bm_box(pt(tcen - 0.014, c - 0.014, zr + rail_h), pt(tcen + 0.014, c + 0.014, zr + rail_h + 0.008)),
                          rng, bevel=0.003)
        g.add(bm_box(pt(f0, u0, z1 - beam_h), pt(f1, u1, z1)), rng, bevel=0.01, segs=2)

    def build_loose_tile(self, s):
        """Cracked slab: 3 chipped pieces split by jagged cracks, beveled, with rubble underneath."""
        box = self.box(s)
        rng = seeded('tile:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        (x0, y0, z0), (x1, y1, z1) = box
        long_ax = 1 if y1 - y0 >= x1 - x0 else 0
        sh = 1 - long_ax
        L0, L1, S0, S1 = box[0][long_ax], box[1][long_ax], box[0][sh], box[1][sh]

        def xy(sv, lv):
            p = [0.0, 0.0]
            p[sh], p[long_ax] = sv, lv
            return p

        slab_b = z1 - min(0.22, 0.65 * (z1 - z0))
        ncr = 2
        cracks = []
        for k in range(ncr):
            base = L0 + (L1 - L0) * (k + 1) / (ncr + 1) + rng.uniform(-0.15, 0.15)
            pts = [(S0 + (S1 - S0) * j / 5, base + rng.uniform(-0.12, 0.12)) for j in range(6)]
            cracks.append(pts)
        gap = 0.006
        bounds = [[(S0 + (S1 - S0) * j / 5, L0) for j in range(6)]] + cracks + [[(S0 + (S1 - S0) * j / 5, L1) for j in range(6)]]
        for k in range(ncr + 1):
            lo = [(sv, lv + (gap if k > 0 else 0)) for sv, lv in bounds[k]]
            hi = [(sv, lv - (gap if k < ncr else 0)) for sv, lv in bounds[k + 1]]
            poly = lo + hi[::-1]
            corners = []                       # the outer corners of the two end pieces get chipped
            if k == 0:
                corners += [len(lo) - 1, 0]
            if k == ncr:
                corners += [len(poly) - 1, len(lo)]
            for i in sorted(corners, reverse=True):
                poly = chip(poly, i, rng.uniform(0.04, 0.1))
            g.add(bm_prism([xy(a, b) for a, b in poly], 2, slab_b, z1), rng, bevel=0.012, segs=2)
        for _ in range(9):  # underside rubble
            c = (rng.uniform(S0 + 0.15, S1 - 0.15), rng.uniform(L0 + 0.15, L1 - 0.15))
            r = rng.uniform(0.06, 0.12)
            pts = []
            for _ in range(14):
                d = rng.standard_normal(3)
                d /= np.linalg.norm(d)
                q = xy(c[0] + d[0] * r, c[1] + d[1] * r)
                pts.append((q[0], q[1], max(z0 + 0.002, min(slab_b + 0.02, slab_b - r * 0.8 + d[2] * r * 0.7))))
            g.add(bm_hull(pts), rng, ao=0.6)

    def build_plate(self, s):
        """Bronze trigger slab: base, raised border and an 8-point star, top flush with max z."""
        box = self.box(s)
        rng = seeded('plate:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        (x0, y0, z0), (x1, y1, z1) = box
        zm = z0 + 0.8 * (z1 - z0)
        g.add(bm_box((x0, y0, z0), (x1, y1, zm)), rng, bevel=0.006, segs=2)
        b = min(0.06, 0.1 * min(x1 - x0, y1 - y0))
        for mn, mx in (((x0, y0), (x1, y0 + b)), ((x0, y1 - b), (x1, y1)), ((x0, y0 + b), (x0 + b, y1 - b)), ((x1 - b, y0 + b), (x1, y1 - b))):
            g.add(bm_box((mn[0], mn[1], zm), (mx[0], mx[1], z1)), rng, bevel=0.003)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        ro = 0.5 * min(x1 - x0, y1 - y0) - b - 0.06
        star = [(cx + (ro if i % 2 == 0 else ro * 0.62) * math.cos(i * math.pi / 8), cy + (ro if i % 2 == 0 else ro * 0.62) * math.sin(i * math.pi / 8)) for i in range(16)]
        g.add(bm_prism(star, 2, zm, z1), rng, bevel=0.003)

    def build_spikes(self, s):
        box = self.box(s)
        rng = seeded('spikes:' + s['id'])
        g = self.group(s['material'], s['cutaway'], s)
        (x0, y0, z0), (x1, y1, z1) = box
        bed_top = z0 + min(0.07, 0.2 * (z1 - z0))
        self.group('stone_floor', s['cutaway']).add(bm_box((x0, y0, z0), (x1, y1, bed_top)), rng, bevel=0.015, segs=2)
        pitch, hw = 0.2, 0.035
        nx, ny = max(1, int((x1 - x0) / pitch)), max(1, int((y1 - y0) / pitch))
        for i in range(nx):
            for j in range(ny):
                cx = x0 + (x1 - x0) * (i + 0.5) / nx
                cy = y0 + (y1 - y0) * (j + 0.5) / ny + (0.25 * (y1 - y0) / ny if i % 2 else 0.0)
                cy = min(cy, y1 - hw)
                sq = lambda z, r: [(cx - r, cy - r, z), (cx + r, cy - r, z), (cx + r, cy + r, z), (cx - r, cy + r, z)]
                g.add(bm_loft([sq(bed_top - 0.01, hw), sq(bed_top + 0.06, hw)], apex=(cx, cy, z1)), rng)

    def build_sconces(self):
        """Iron sconce under each torch, ray-cast onto the dressed surface behind it."""
        torches = self.p.get('torches', [])
        if not torches:
            return
        trees = []
        for g in self.groups.values():
            if not g.interactable_id and g.bm.faces:
                g.bm.normal_update()
                trees.append(BVHTree.FromBMesh(g.bm))
        iron = self.group(IRON, False)
        for t in torches:
            p = Vector(t['pos'])
            rng = seeded('sconce:' + t['id'])
            o = p + Vector((0, 0, -0.22))
            best = None
            for d in (Vector((1, 0, 0)), Vector((-1, 0, 0)), Vector((0, 1, 0)), Vector((0, -1, 0))):
                for tree in trees:
                    hit = tree.ray_cast(o, d, 2.0)
                    if hit[0] is not None and (best is None or hit[3] < best[1]):
                        best = (d, hit[3])
            if best is None:
                print(f'[build_priors] torch {t["id"]}: no wall within 2 m; sconce skipped', flush=True)
                continue
            d, L = best
            side = Vector((0, 0, 1)).cross(d)
            up = Vector((0, 0, 1))
            c = Vector((p.x, p.y, 0))
            zt = p.z - 0.13
            rings = [[(x, y, z) for x, y in ngon(p.x, p.y, r)] for z, r in ((zt, 0.075), (zt - 0.035, 0.068), (zt - 0.11, 0.032))]
            iron.add(bm_loft(rings, apex=(p.x, p.y, zt - 0.2)), rng, bevel=0.004)
            arm_len = 0.5 * L + 0.02
            iron.add(bm_obox(c + d * (0.5 * L + 0.01) + up * (p.z - 0.2), d * arm_len, side * 0.014, up * 0.014), rng, bevel=0.003)
            a = c + d * 0.03 + up * (p.z - 0.28)
            b = c + d * (L + 0.02) + up * (p.z - 0.52)
            ax = (b - a) * 0.5
            nrm = ax.cross(side).normalized()
            iron.add(bm_obox((a + b) * 0.5, ax, side * 0.011, nrm * 0.011), rng, bevel=0.003)
            iron.add(bm_obox(c + d * (L - 0.012) + up * (p.z - 0.36), d * 0.014, side * 0.06, up * 0.17), rng, bevel=0.006, segs=2)

    def build(self):
        by_kind = {'gate': 'iron_gate', 'loose_tile': 'loose_stone', 'pressure_plate': 'pressure_plate'}
        for s in self.solids:
            it = self.moving.get(s['id'])
            m = by_kind[it['kind']] if it else s['material']   # moving solids build by interactable kind
            if m == 'iron_gate':
                self.build_gate(s)
            elif m == 'loose_stone':
                self.build_loose_tile(s)
            elif m == 'pressure_plate':
                self.build_plate(s)
            elif m == 'stone_floor':
                self.build_floor(s)
            elif m == 'stone_pillar':
                self.build_pillar(s)
            elif m == 'wood_lintel':
                self.build_lintel(s)
            elif m == 'iron_spikes':
                self.build_spikes(s)
            else:
                self.build_wall(s)
        self.build_sconces()


# ───────────────────────────── main ─────────────────────────────

def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--priors', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache', default=None, help='Poly Haven cache dir (default <scene>/assets/polyhaven)')
    ap.add_argument('--res', default='1k', choices=['1k', '2k'])
    ap.add_argument('--offline', action='store_true', help='skip downloads; procedural textures only')
    ap.add_argument('--tex-size', type=int, default=512, help='procedural fallback resolution')
    args = ap.parse_args(argv)
    priors_path = Path(args.priors).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache).resolve() if args.cache else priors_path.parent / 'assets' / 'polyhaven'
    raw = priors_path.read_bytes()
    priors = json.loads(raw)
    pal = parse_palette()

    b = Builder(priors, pal)
    b.build()
    meshes, used = [], set()
    for g in b.groups.values():
        info = g.export(out / f'{g.id}.hmesh')
        if not info:
            continue
        used.add(g.material)
        meshes.append(dict(id=g.id, file=f'{g.id}.hmesh', material=g.material, cutaway=g.cutaway,
                           dynamic=bool(g.interactable_id), solidId=g.solid_id, interactableId=g.interactable_id, **info))
        print(f'[build_priors] {g.id}: nv={info["nv"]} nt={info["nt"]}', flush=True)
    meshes.sort(key=lambda m: (m['dynamic'], m['id']))
    materials = {name: build_material(name, pal.get(name, pal['default']), out, cache, args.res, args.offline, args.tex_size)
                 for name in sorted(used)}
    manifest = dict(
        schemaVersion=1,
        sceneId=priors.get('id'),
        generator='tools/build_priors_blender.py',
        blender=bpy.app.version_string,
        priors=priors_path.name,
        priorsSha256=hashlib.sha256(raw).hexdigest(),
        format=dict(hmesh='HMSH v1: 16 B header, 48 B vertices (pos3 nrm3 uv2 extra4=[styleId, ao, wear, 1]), u32 CCW indices',
                    uv='world metres / material.tileMeters, box-projected, per-stone offset',
                    alb='sRGB', nrm='tangent space, +Y (green) along +v; file rows top-first = v 0→1 '
                    '(OpenGL maps with rows flipped at export)', orm='R=AO G=Roughness B=Metallic',
                    orientation='every map: file row 0 (top) is v = 0, as renderer_3d.js uploads and samples it'),
        normalProbe=write_normal_probes(out),
        torchSconces=True,
        materials=materials,
        meshes=meshes,
    )
    (out / 'art_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    tris = sum(m['nt'] for m in meshes)
    print(f'[build_priors] wrote {len(meshes)} meshes ({tris} tris) + {len(materials)} materials to {out}', flush=True)


if __name__ == '__main__':
    try:
        main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
