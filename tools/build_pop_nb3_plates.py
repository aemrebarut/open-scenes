"""tools/build_pop_nb3_plates.py — scene_priors.json + art bundle → Nano Banana 3 photoreal room plates (headless Blender 5.3+).

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_pop_nb3_plates.py -- \
        --priors scenes/04-pop-dungeon/scene_priors.json --bundle scenes/04-pop-dungeon/bundle \
        [--out <bundle>/plates] [--cache <scene>/assets/nb3_cache] [--width 2048 --height 1152] \
        [--rooms room_01_entry,room_02_gate,room_03_chasm] [--skip-nb3] [--force-guides] [--force-nb3] [--env-dir DIR]

Per room of scene_priors.json (wiki/live_world_v2.md §1 — no room coordinate is typed here):

  1. Blender renders from the room's exact camera2d pose (vertical-FOV lock, camera_rig.js near/far):
       guide      Cycles colour render of the STATIC, non-cutaway art meshes only (art_manifest.json
                  dynamic=false, cutaway=false): no gate, loose tiles, pressure plate, front walls, Prince or
                  flame geometry, so nothing that moves at runtime is baked into a plate. Torch point lights
                  at torch.pos + a cool fill; the outer void is pure black. Rendered at NB3's own output size
                  (--nb3-canvas, 2720x1530 for 2K 16:9; same vertical FOV) so NB3 never resamples it; the
                  plate is a uniform downscale (+ centred crop if the canvas is wider), exact by camera math.
       macro_nrm  world normals at plate size (alpha = geometry mask), rotated into camera space with the
                  camera2d basis.
     Built-in checks: room bounds projected through Blender's camera match the manifest viewProj (< 1e-5),
     and the macro normals face the camera with the floor below the ceiling (no axis or row flips).
  2. Three cached Nano Banana 3 passes per room (content-addressed; reruns cost $0):
       lit ← guide (photoreal, torch-lit)   base ← lit (torches off)   nrm ← base (camera-space normals)
     Each pass is phase-correlated against its input in three horizontal windows (lockShiftPx) and checked for
     geometry it painted black although its input was not (voidLeak); either failing aborts the build.
  3. Linear-HDR split (IEC sRGB): torch = smoothstep-gated max(0, lin(lit) − lin(base)), base = lin(lit) − torch,
     so lin(base.jpg) + flicker · torchGain · lin(torch.jpg) reconstructs lit at flicker 1 (checked after the
     JPEG round trip).
  4. Macro-anchored RNM fusion (harness/lib/nano_banana_3.py) of NB3's micro-normals onto the macro normals,
     written as standard OpenGL camera-space RGB (+X camRight, +Y camUp, +Z camBack).
  5. plates_manifest.json (tracked). plates/*.jpg and the cache are gitignored.

Orientation: Blender pixel buffers are bottom-row-first and plates are saved from them unflipped, so every JPEG
is upright (file row 0 = top of frame = plateUV.v 0, plateUV = (ndc.x/2 + 0.5, 0.5 − ndc.y/2)). The art
bundle's maps are stored rows-flipped (art_manifest.json format.orientation: file row 0 = v 0), so they are
flipped back once on load and sample natively in Blender (OpenGL normal maps, no green-channel tricks).

Security: GEMINI_API_KEY comes from the environment or a .env (repo root, else the main checkout of a git
worktree); it is never printed, logged, cached or written, and authenticated requests refuse redirects.
"""

import argparse
import base64
import hashlib
import importlib
import json
import math
import os
import struct
import subprocess
import sys
import time
import types
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

REPO = Path(__file__).resolve().parent.parent
NEAR, FAR = 0.1, 120.0              # web/engine/camera_rig.js createCameraRig defaults
WORLD_UP = (0.0, 0.0, 1.0)
NB3_SIZE = '2K'
NB3_TIMEOUT_S = 420
NB3_RETRY_CODES = {429, 500, 502, 503, 504}
NB3_BACKOFF_S = (2, 6, 15)
LOCK_MAX_SHIFT_PX = 3               # pixel-lock tolerance per pass (plate pixels)
BLACK = 0.03                        # sRGB max-channel level counted as void black
VOID_LEAK_MAX = 0.01                # max share of geometry pixels a pass may paint black ...
LEAK_OPEN_PX = 3                    # ... in regions wider than 2 * 3 + 1 px
RECON_MAX_RMSE = 0.008              # linear, after the JPEG round trip
JPEG_Q_COLOR, JPEG_Q_NRM = 93, 94

# Guide look. Hashed into the guide cache key, so any change re-renders the guides (and re-runs NB3).
GUIDE = dict(
    samples=48, max_bounces=4, diffuse_bounces=2, glossy_bounces=2,
    torch_watts_per_intensity=30.0,  # Cycles W per scene_priors torch.intensity unit (6 → 180 W)
    torch_radius=0.08,
    fill_watts=400.0, fill_size=4.0, fill_color=(0.45, 0.58, 0.85), fill_lift=1.5,
    exposure=0.3,
)
MACRO_SAMPLES = 16

SHARED_STYLE = (
    "Carved, weathered sandstone ashlar masonry, damp darker lower courses, crisp dark crevice ambient occlusion, "
    "faint soot streaks on the stone above each wall sconce. Warm amber torchlight pools on the stone around each "
    "wall sconce; cool deep slate-blue ambient moonlight in the shadowed recesses."
)
LIT_PROMPT = (
    "Repaint this 3D guide render as a photorealistic 35mm cinema still of an ancient Persian sandstone palace "
    "dungeon, seen as a side-on cutaway cross-section. Exact 1:1 pixel lock with the guide: keep every architectural "
    "edge, flagstone, terrace ledge, archway voussoir, fluted column, timber lintel, pit opening, iron spike and "
    "forged-iron wall sconce at exactly the same pixel position, size, perspective and framing; do not move, crop, "
    "zoom, reframe, add or remove any architecture. {style} This room: {anchor}. Strict constraints: pure solid black "
    "(#000000) only where the guide is already pure black; every other pixel stays solid stone, including the cut "
    "front faces of the floor slab, terrace and ceiling, which run all the way to the frame edges at their full "
    "height; no vignette; no people or characters; no text, HUD or UI; "
    "no flames or fire in the sconce cups (leave each cup as dark forged iron, with only a warm glow on the "
    "surrounding stone); do not add gates, bars, doors, planks or floor tiles into any empty opening or gap."
)
BASE_PROMPT = (
    "Turn OFF every wall torch: remove all warm orange and amber torchlight and warm glow from every surface, keeping "
    "every stone, crack, mortar joint, sconce and architectural edge 100% pixel-identical to the input (same position, "
    "size, perspective and framing). Relight uniformly with dim, cool slate-blue indirect ambient moonlight bounce so "
    "all stone detail remains clearly legible. Pure black only where the input is already pure black; add no objects, "
    "gates, flames or people."
)
NRM_HINT = (
    " Ancient carved sandstone ashlar dungeon interior with masonry joints, beveled flagstones, columns, timber "
    "lintel, and iron sconces; render the solid black outer void outside the dungeon cross-section as pure black "
    "(0, 0, 0)."
)


def log(msg):
    print(f'[nb3_plates] {msg}', flush=True)


def sha256(data):
    return hashlib.sha256(data if isinstance(data, bytes) else data.encode('utf-8')).hexdigest()


# ───────────────────────────── Nano Banana 3 client ─────────────────────────────

def import_nb3_lib():
    """harness/lib/nano_banana_3.py supplies MODEL, the endpoint, NORMALS_PROMPT_BASE, the .env key loader and the
    RNM fusion. Its module-level `from PIL import Image` only serves its CLI/PIL decoders, which this tool never
    calls; Blender's Python ships no PIL, so a placeholder satisfies that one import and is removed afterwards."""
    sys.path.insert(0, str(REPO / 'harness' / 'lib'))
    try:
        import PIL  # noqa: F401
        return importlib.import_module('nano_banana_3')
    except ImportError:
        pass
    stub = types.ModuleType('PIL')
    stub.Image = None
    sys.modules['PIL'] = stub
    try:
        return importlib.import_module('nano_banana_3')
    finally:
        del sys.modules['PIL']


NB3 = import_nb3_lib()


def load_api_key(env_dir):
    roots = [Path(env_dir)] if env_dir else [REPO]
    if not env_dir:
        try:  # running from a git worktree: the .env lives in the main checkout
            common = subprocess.run(['git', '-C', str(REPO), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
                                    capture_output=True, text=True, timeout=10).stdout.strip()
            if common:
                roots.append(Path(common).parent)
        except (OSError, subprocess.SubprocessError):
            pass
    for root in roots:
        try:
            return NB3.load_gemini_api_key(root)
        except RuntimeError:
            continue
    raise RuntimeError('GEMINI_API_KEY not found in the environment or in a .env (repo root / main checkout / --env-dir)')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f'NB3: refused HTTP {code} redirect on an authenticated request')


def image_info(data):
    """(ext, mime, width, height) from PNG / JPEG bytes."""
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        w, h = struct.unpack('>II', data[16:24])
        return '.png', 'image/png', w, h
    if data[:2] == b'\xff\xd8':
        o = 2
        while o + 9 < len(data):
            marker, seg = struct.unpack('>HH', data[o:o + 4])
            if 0xffc0 <= marker <= 0xffcf and marker not in (0xffc4, 0xffc8, 0xffcc):
                h, w = struct.unpack('>HH', data[o + 5:o + 9])
                return '.jpg', 'image/jpeg', w, h
            o += 2 + seg
    raise RuntimeError('NB3: not a PNG/JPEG image')


def nb3_payloads(data, prompt, aspect):
    """Request bodies, tried in order while the API answers HTTP 400 (schema rejection)."""
    _, mime, _, _ = image_info(data)
    base = dict(model=NB3.MODEL, input=[dict(type='image', mime_type=mime, data=base64.b64encode(data).decode('ascii')),
                                        dict(type='text', text=prompt)])
    yield dict(base, response_modalities=['image'],
               generation_config=dict(thinking_level='high', image_config=dict(image_size=NB3_SIZE, aspect_ratio=aspect)))
    # the shape harness/lib/nano_banana_3.py call_nb3_interactions sends
    yield dict(base, generation_config=dict(thinking_level='high'),
               response_format=dict(type='image', mime_type='image/png', image_size=NB3_SIZE))
    yield dict(base, response_modalities=['image'], generation_config=dict(thinking_level='high'))


def nb3_extract_image(res):
    for st in res.get('steps', []):
        if st.get('type') == 'model_output':
            for c in st.get('content', []):
                if c.get('type') == 'image' and c.get('data'):
                    return base64.b64decode(c['data'])
    for c in res.get('outputs', []):
        if c.get('type') == 'image' and c.get('data'):
            return base64.b64decode(c['data'])
    raise RuntimeError(f'NB3 returned no image (response keys: {sorted(res)})')


def call_nb3(key, data, prompt, aspect):
    opener = urllib.request.build_opener(NoRedirect())
    rejected = []
    for body in nb3_payloads(data, prompt, aspect):
        payload = json.dumps(body).encode('utf-8')
        for attempt in range(len(NB3_BACKOFF_S) + 1):
            req = urllib.request.Request(NB3.INTERACTIONS_URL, data=payload, method='POST', headers={
                'x-goog-api-key': key, 'Content-Type': 'application/json', 'Api-Revision': NB3.API_REVISION})
            try:
                with opener.open(req, timeout=NB3_TIMEOUT_S) as resp:
                    return nb3_extract_image(json.loads(resp.read().decode('utf-8')))
            except urllib.error.HTTPError as e:
                detail = e.read().decode('utf-8', 'ignore')[:400].replace(key, '<redacted>')
                if e.code in NB3_RETRY_CODES and attempt < len(NB3_BACKOFF_S):
                    log(f'NB3 HTTP {e.code}; retrying in {NB3_BACKOFF_S[attempt]} s')
                    time.sleep(NB3_BACKOFF_S[attempt])
                    continue
                if e.code == 400:
                    rejected.append(detail)
                    log('NB3 HTTP 400 for this request shape; trying the next one')
                    break
                raise RuntimeError(f'NB3 HTTP {e.code}: {detail}') from None
            except (urllib.error.URLError, TimeoutError) as e:
                if attempt < len(NB3_BACKOFF_S):
                    log(f'NB3 network error ({type(e).__name__}); retrying in {NB3_BACKOFF_S[attempt]} s')
                    time.sleep(NB3_BACKOFF_S[attempt])
                    continue
                raise RuntimeError(f'NB3 network error: {type(e).__name__}') from None
    raise RuntimeError('NB3 rejected every request shape: ' + ' | '.join(rejected))


class NB3Cache:
    """Content-addressed raw NB3 outputs: <cache>/<roomId>_<pass>_<key>.{png,jpg} + .meta.json (never the API key)."""

    def __init__(self, root, force, env_dir, aspect):
        self.root, self.force, self.env_dir, self.aspect = root, force, env_dir, aspect
        self.key = None
        self.calls = 0

    def run(self, room_id, pass_name, prompt, src):
        key = sha256(f'{NB3.MODEL}|{pass_name}|{prompt}|{sha256(src)}')[:16]
        stem = f'{room_id}_{pass_name}_{key}'
        hits = sorted(p for p in self.root.glob(stem + '.*') if p.suffix in ('.png', '.jpg'))
        if hits and not self.force:
            log(f'{room_id} {pass_name}: cache hit {hits[0].name}')
            return hits[0], key
        if self.key is None:
            self.key = load_api_key(self.env_dir)
        log(f'{room_id} {pass_name}: calling {NB3.MODEL} ({NB3_SIZE})')
        t0 = time.time()
        data = call_nb3(self.key, src, prompt, self.aspect)
        self.calls += 1
        ext, _, w, h = image_info(data)
        for p in hits:
            p.unlink()
        path = self.root / (stem + ext)
        tmp = path.with_name(path.name + '.part')
        tmp.write_bytes(data)
        os.replace(tmp, path)
        meta = dict(roomId=room_id, **{'pass': pass_name}, model=NB3.MODEL, inputSha256=sha256(src),
                    promptSha256=sha256(prompt), bytes=len(data), rawSize=[w, h],
                    createdUtc=datetime.now(timezone.utc).isoformat(timespec='seconds'))
        (self.root / (stem + '.meta.json')).write_text(json.dumps(meta, indent=2) + '\n')
        log(f'{room_id} {pass_name}: {w}x{h} {ext} {len(data) // 1024} KB in {time.time() - t0:.0f} s')
        return path, key


def room_anchor(priors, room):
    """One-line description of what the room's static guide shows, derived from scene_priors.json."""
    rid = room['id']
    kinds = {i['kind'] for i in priors['interactables'] if i['roomId'] == rid}
    solids = [s for s in priors['solids'] if s['roomId'] == rid and not s.get('cutaway')]
    ledged = {l['solidId'] for l in priors['ledges'] if l['roomId'] == rid}
    bits = []
    if any(s['id'] in ledged and s['min'][2] >= 0 and s['max'][2] - s['min'][2] > 0.5 for s in solids):
        bits.append('a raised stone terrace platform whose crisp top edge is a grip ledge')
    if any(s['material'] == 'wood_lintel' for s in solids):
        bits.append('a low, heavy timber lintel with masonry above it forming a crouch passage')
    if 'pressure_plate' in kinds:
        bits.append('a plain flagstone floor')
    if 'gate' in kinds:
        bits.append('an open, completely empty gateway beneath a carved stone header (no portcullis, bars, grille or '
                    'door in the opening)')
    if 'spikes' in kinds or 'loose_tile' in kinds:
        bits.append('an open pit in the floor with forged iron spikes at its bottom and nothing bridging it (no tiles, '
                    'planks or bridge across the gap)')
    if 'exit_door' in kinds:
        bits.append('a studded wooden exit door in a pointed stone portal on the back wall')
    bits.append('pointed Persian archways, fluted columns and forged-iron wall sconces')
    return '; '.join(bits)


# ───────────────────────────── Blender scene ─────────────────────────────

def load_hmesh(path):
    buf = path.read_bytes()
    magic, ver, nv, nt = struct.unpack_from('<4sIII', buf)
    if magic != b'HMSH' or ver != 1 or len(buf) != 16 + nv * 48 + nt * 12:
        raise RuntimeError(f'{path.name}: not an HMSH v1 file of the declared size')
    V = np.frombuffer(buf, '<f4', nv * 12, 16).reshape(nv, 12)
    I = np.frombuffer(buf, '<u4', nt * 3, 16 + nv * 48).reshape(nt, 3)
    return V, I


def load_texture(path, colorspace):
    """Art maps are stored rows-flipped (file row 0 = v 0); flip once so Blender's UV sampling is native."""
    src = bpy.data.images.load(str(path), check_existing=False)
    w, h = src.size
    px = np.empty(w * h * 4, np.float32)
    src.pixels.foreach_get(px)
    bpy.data.images.remove(src)
    img = bpy.data.images.new(path.stem, w, h, alpha=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.ascontiguousarray(px.reshape(h, w, 4)[::-1]).ravel())
    return img


def pbr_material(name, entry, bundle):
    mat = bpy.data.materials.new(f'mat_{name}')
    nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']

    def tex(key, colorspace):
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = load_texture(bundle / entry[key], colorspace)
        node.interpolation = 'Linear'
        node.extension = 'REPEAT'
        return node

    alb, orm, nrm = tex('alb', 'sRGB'), tex('orm', 'Non-Color'), tex('nrm', 'Non-Color')
    sep = nt.nodes.new('ShaderNodeSeparateColor')          # ORM: R = AO, G = roughness, B = metallic
    nt.links.new(orm.outputs['Color'], sep.inputs['Color'])
    ao = nt.nodes.new('ShaderNodeVectorMath')
    ao.operation = 'MULTIPLY'
    nt.links.new(alb.outputs['Color'], ao.inputs[0])
    nt.links.new(sep.outputs['Red'], ao.inputs[1])
    nt.links.new(ao.outputs['Vector'], bsdf.inputs['Base Color'])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
    nmap = nt.nodes.new('ShaderNodeNormalMap')
    nmap.space = 'TANGENT'
    nmap.uv_map = 'UVMap'
    nt.links.new(nrm.outputs['Color'], nmap.inputs['Color'])
    nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    return mat


def macro_normal_material():
    """Emission = world shading normal * 0.5 + 0.5 (rotated into camera space in NumPy with the camera2d basis)."""
    mat = bpy.data.materials.new('macro_normal')
    nt = mat.node_tree
    nt.nodes.clear()
    geo = nt.nodes.new('ShaderNodeNewGeometry')
    enc = nt.nodes.new('ShaderNodeVectorMath')
    enc.operation = 'MULTIPLY_ADD'
    enc.inputs[1].default_value = (0.5, 0.5, 0.5)
    enc.inputs[2].default_value = (0.5, 0.5, 0.5)
    emi = nt.nodes.new('ShaderNodeEmission')
    emi.inputs['Strength'].default_value = 1.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(geo.outputs['Normal'], enc.inputs[0])
    nt.links.new(enc.outputs['Vector'], emi.inputs['Color'])
    nt.links.new(emi.outputs['Emission'], out.inputs['Surface'])
    return mat


def look_at(eye, target, up=WORLD_UP):
    """camera_rig.js mat4LookAt basis: f = norm(target − eye), s = norm(f × up), u = s × f."""
    eye, target, up = (np.asarray(v, np.float64) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    return s, np.cross(s, f), f


def view_proj(eye, target, fov_deg, aspect):
    """Row-major float64 proj @ view with camera_rig.js mat4LookAt / mat4PerspectiveZO (WebGPU NDC z ∈ [0, 1])."""
    s, u, f = look_at(eye, target)
    e = np.asarray(eye, np.float64)
    view = np.array([[*s, -s @ e], [*u, -u @ e], [*-f, f @ e], [0, 0, 0, 1]])
    fy = 1.0 / math.tan(math.radians(fov_deg) / 2)
    nf = 1.0 / (NEAR - FAR)
    proj = np.array([[fy / aspect, 0, 0, 0], [0, fy, 0, 0], [0, 0, FAR * nf, NEAR * FAR * nf], [0, 0, -1, 0]])
    return proj @ view


def place(ob, eye, target):
    """Object looking from eye to target (Blender cameras/area lights: local +X right, +Y up, −Z forward)."""
    s, u, f = look_at(eye, target)
    ob.matrix_world = Matrix([[s[i], u[i], -f[i], eye[i]] for i in range(3)] + [[0, 0, 0, 1]])


def build_scene(priors, art, bundle):
    scene = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    world = bpy.data.worlds.new('void')
    bg = world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (0, 0, 0, 1)
    bg.inputs['Strength'].default_value = 0.0
    scene.world = world

    statics = [m for m in art['meshes'] if not m['dynamic'] and not m['cutaway']]
    mats = {}
    for m in statics:
        if m['material'] not in mats:
            mats[m['material']] = pbr_material(m['material'], art['materials'][m['material']], bundle)
        V, I = load_hmesh(bundle / m['file'])
        if (len(V), len(I)) != (m['nv'], m['nt']):
            raise RuntimeError(f'{m["file"]}: nv/nt differ from art_manifest.json')
        me = bpy.data.meshes.new(m['id'])
        me.from_pydata(V[:, :3].tolist(), [], I.tolist())
        me.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.ascontiguousarray(V[I.ravel(), 6:8]).ravel())
        me.shade_smooth()
        me.normals_split_custom_set_from_vertices(V[:, 3:6].tolist())
        me.materials.append(mats[m['material']])
        scene.collection.objects.link(bpy.data.objects.new(m['id'], me))
    log(f'loaded {len(statics)} static meshes: {", ".join(m["id"] for m in statics)} '
        f'(excluded: {", ".join(m["id"] for m in art["meshes"] if m["dynamic"] or m["cutaway"])})')

    for t in priors.get('torches', []):
        ld = bpy.data.lights.new(t['id'], 'POINT')
        ld.color = t['color']
        ld.energy = GUIDE['torch_watts_per_intensity'] * t['intensity']
        ld.shadow_soft_size = GUIDE['torch_radius']
        ob = bpy.data.objects.new(t['id'], ld)
        ob.location = t['pos']
        scene.collection.objects.link(ob)
    fd = bpy.data.lights.new('cool_fill', 'AREA')
    fd.color = GUIDE['fill_color']
    fd.energy = GUIDE['fill_watts']
    fd.size = GUIDE['fill_size']
    fill = bpy.data.objects.new('cool_fill', fd)
    scene.collection.objects.link(fill)
    cam = bpy.data.objects.new('camera2d', bpy.data.cameras.new('camera2d'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam, fill, macro_normal_material()


def set_camera(cam, room):
    c = room['camera2d']
    cd = cam.data
    cd.type = 'PERSP'
    cd.sensor_fit = 'VERTICAL'        # camera2d.fovDeg is vertical (camera_rig.js); Blender defaults to horizontal
    cd.sensor_height = 36.0
    cd.angle_y = math.radians(c['fovDeg'])
    cd.shift_x = cd.shift_y = 0.0
    cd.clip_start, cd.clip_end = NEAR, FAR
    place(cam, c['pos'], c['target'])


def check_pixel_lock(scene, cam, room, vp, plate_wh, canvas_wh):
    """Room bounds corners + centre through Blender's camera vs the manifest viewProj, at plate and canvas size."""
    (W, H), (Wc, Hc) = plate_wh, canvas_wh
    lo, hi = room['bounds']['min'], room['bounds']['max']
    pts = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    pts.append(tuple(0.5 * (a + b) for a, b in zip(lo, hi)))
    worst = 0.0
    for res_x, res_y in ((W, H), (Wc, Hc)):
        scene.render.resolution_x, scene.render.resolution_y = res_x, res_y
        k = (res_x / res_y) / (W / H)           # plate frame width as a fraction of this frame's width
        for p in pts:
            co = world_to_camera_view(scene, cam, Vector(p))
            clip = vp @ np.array([*p, 1.0])
            ndc = clip[:3] / clip[3]
            u_gpu, v_gpu = ndc[0] * 0.5 + 0.5, 0.5 - ndc[1] * 0.5
            u_bl = 0.5 + (co.x - 0.5) * k
            worst = max(worst, abs(u_bl - u_gpu), abs(co.y - (1.0 - v_gpu)))
    if worst > 1e-5:
        raise RuntimeError(f'{room["id"]}: Blender camera drifts {worst:.2e} from viewProj (pixel lock broken)')
    return worst


def render(scene, path):
    tmp = path.with_name(path.stem + '.part' + path.suffix)
    scene.render.filepath = str(tmp)
    bpy.ops.render.render(write_still=True)
    os.replace(tmp, path)


def render_guide(scene, fill, room, canvas_wh, path):
    c = room['camera2d']
    place(fill, [c['pos'][0], c['pos'][1], c['pos'][2] + GUIDE['fill_lift']], c['target'])
    r, cy = scene.render, scene.cycles
    r.engine = 'CYCLES'
    cy.device = 'CPU'
    cy.samples = GUIDE['samples']
    cy.use_denoising = True
    cy.max_bounces = GUIDE['max_bounces']
    cy.diffuse_bounces = GUIDE['diffuse_bounces']
    cy.glossy_bounces = GUIDE['glossy_bounces']
    cy.seed = 0
    r.resolution_x, r.resolution_y = canvas_wh
    r.resolution_percentage = 100
    r.film_transparent = False
    r.dither_intensity = 0.0
    scene.view_layers[0].material_override = None
    scene.view_settings.view_transform = 'AgX'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = GUIDE['exposure']
    scene.view_settings.gamma = 1.0
    im = r.image_settings
    im.file_format, im.color_mode, im.color_depth, im.compression = 'PNG', 'RGB', '8', 15
    t0 = time.time()
    render(scene, path)
    log(f'{room["id"]}: guide {canvas_wh[0]}x{canvas_wh[1]} rendered in {time.time() - t0:.0f} s')


def render_macro(scene, macro_mat, room, plate_wh, path):
    r, cy = scene.render, scene.cycles
    r.engine = 'CYCLES'
    cy.device = 'CPU'
    cy.samples = MACRO_SAMPLES
    cy.use_denoising = False
    cy.max_bounces = 0
    cy.seed = 0
    r.resolution_x, r.resolution_y = plate_wh
    r.resolution_percentage = 100
    r.film_transparent = True
    scene.view_layers[0].material_override = macro_mat
    im = r.image_settings
    im.file_format, im.color_mode, im.color_depth, im.exr_codec = 'OPEN_EXR', 'RGBA', '32', 'ZIP'
    try:
        render(scene, path)
    finally:
        scene.view_layers[0].material_override = None
    log(f'{room["id"]}: macro normals rendered')


# ───────────────────────────── image math ─────────────────────────────

def read_rgba(path, size=None):
    """Float RGBA in Blender's bottom-row-first order, raw values (no colour conversion); optional resample."""
    img = bpy.data.images.load(str(path), check_existing=False)
    img.colorspace_settings.name = 'Non-Color'
    w, h = img.size
    if size and (w, h) != tuple(size):
        img.scale(*size)
        w, h = size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)


def to_plate(path, canvas_wh, plate_wh):
    """Canvas-framed image → plate frame: uniform scale to plate height, centred crop to plate width."""
    (Wc, Hc), (W, H) = canvas_wh, plate_wh
    _, _, w, h = image_info(path.read_bytes())
    if (w, h) != (Wc, Hc):
        if abs((w / h) / (Wc / Hc) - 1) > 0.04:
            raise RuntimeError(f'{path.name}: {w}x{h} does not match the {Wc}x{Hc} canvas aspect')
        log(f'warning: {path.name} is {w}x{h}, not the {Wc}x{Hc} canvas; resampling (lockShiftPx measures the effect)')
    ws = Wc * H // Hc
    px = read_rgba(path, (ws, H))
    off = (ws - W) // 2
    return np.ascontiguousarray(px[:, off:off + W])


def write_jpeg(path, rgb, quality):
    """Writes a bottom-row-first buffer unflipped → upright JPEG (file row 0 = top of frame)."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(path.stem, w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(rgb, 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = 'JPEG'
    img.save(filepath=str(path), quality=quality)
    bpy.data.images.remove(img)


def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(np.float32)


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def dilate(mask, iters):
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1)
        m = np.max([p[dy:dy + m.shape[0], dx:dx + m.shape[1]] for dy in range(3) for dx in range(3)], axis=0)
    return m


def luma(rgb):
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def phase_shift(a, b):
    """Integer (dx, dy) that b must move by to register onto a (Hann-windowed phase correlation)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    R = A * np.conj(B)
    r = np.fft.irfft2(R / np.maximum(np.abs(R), 1e-12), s=a.shape)
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    dy = iy - a.shape[0] if iy > a.shape[0] // 2 else iy
    dx = ix - a.shape[1] if ix > a.shape[1] // 2 else ix
    return int(dx), int(-dy)   # −dy: buffers are bottom-row-first, report image-down as +y


def lock_shift(ref_rgb, out_rgb):
    """Max |shift| (px) of out vs ref over left / centre / right thirds, on log-luminance gradient magnitude:
    a translation shows in all three windows, a horizontal stretch as opposite shifts at the edges."""
    def edges(rgb):
        l = np.log(luma(rgb) + 0.02)
        gy, gx = np.gradient(l)
        return np.hypot(gx, gy)
    ea, eb = edges(ref_rgb), edges(out_rgb)
    third = ea.shape[1] // 3
    shifts = [phase_shift(ea[:, i * third:(i + 1) * third], eb[:, i * third:(i + 1) * third]) for i in range(3)]
    return max(max(abs(dx), abs(dy)) for dx, dy in shifts), shifts


def split_torch(lit, base_raw):
    """Energy-conserving linear-HDR split: lin(lit) == L_base + L_torch exactly before encoding."""
    L_lit, L_off = srgb_to_linear(lit), srgb_to_linear(base_raw)
    delta = np.maximum(0.0, L_lit - L_off)
    reach = np.maximum(luma(delta), 0.65 * delta[..., 0])       # warm-aware reach (wiki/proxy.md)
    L_torch = delta * smoothstep(0.002, 0.008, reach)[..., None]
    L_base = np.clip(L_lit - L_torch, 0.0, 1.0)
    return L_lit, L_base, L_torch


def camera_normals(macro, s, u, f):
    """Plate-size macro render → (camera-space unit normals with void = +Z, geometry mask, world normals).
    Blender float buffers are premultiplied, so silhouette pixels are un-premultiplied before decoding."""
    alpha = macro[..., 3]
    geom = alpha > 0.5
    n = macro[..., :3] / np.maximum(alpha, 1e-6)[..., None] * 2.0 - 1.0
    n_cam = np.stack([n @ s, n @ u, n @ -f], axis=-1).astype(np.float32)
    n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-6)
    n_cam[~geom] = (0.0, 0.0, 1.0)
    return n_cam, geom, n


def check_macro(room_id, n_cam, n_world, geom):
    """Guards against camera-axis flips and an upside-down buffer before anything is sent to NB3."""
    cover = geom.mean()
    nz_med = float(np.median(n_cam[geom][:, 2]))
    facing = geom & (n_world[..., 1] < -0.95)                  # surfaces facing −Y (toward the default camera)
    rows = np.arange(geom.shape[0])[:, None] * np.ones_like(geom, dtype=np.float32)
    up, down = geom & (n_world[..., 2] > 0.9), geom & (n_world[..., 2] < -0.9)
    ok = (cover > 0.3 and nz_med > 0.3 and facing.mean() > 0.2 and float(np.median(n_cam[facing][:, 2])) > 0.85
          and up.any() and down.any() and rows[up].mean() < rows[down].mean())   # floors below ceilings
    log(f'{room_id}: macro coverage {cover:.2f}, median n_cam.z {nz_med:.2f}, camera-facing {facing.mean():.2f}')
    if not ok:
        raise RuntimeError(f'{room_id}: macro normal self-check failed (camera axes or row order flipped?)')


def fuse_normals(n_cam, geom, nrm_rgb):
    """NB3 normals (inverted-R prompt contract) fused onto the macro normals → OpenGL RGB (+X right, +Y up, +Z back)."""
    n_nb3 = np.stack([1.0 - 2.0 * nrm_rgb[..., 0], 2.0 * nrm_rgb[..., 1] - 1.0, 2.0 * nrm_rgb[..., 2] - 1.0], axis=-1)
    n_nb3 /= np.maximum(np.linalg.norm(n_nb3, axis=-1, keepdims=True), 1e-6)
    valid = (nrm_rgb.max(axis=-1) > 0.03) & geom
    fused = NB3.fuse_macro_with_nb3_normals(n_cam, n_nb3, valid_mask=valid, detail_sigma_px=12.0, detail_gain=1.0,
                                            auto_flip_x=True, camera_space_z_floor=0.05)
    fused[~geom] = (0.0, 0.0, 1.0)
    return fused * 0.5 + 0.5, float(valid.sum() / max(geom.sum(), 1))


# ───────────────────────────── per room ─────────────────────────────

def process_room(ctx, room):
    rid, c = room['id'], room['camera2d']
    scene, cam = ctx['scene'], ctx['cam']
    (W, H), canvas = ctx['plate'], ctx['canvas']
    s, u, f = look_at(c['pos'], c['target'])
    vp = view_proj(c['pos'], c['target'], c['fovDeg'], W / H)
    set_camera(cam, room)
    err = check_pixel_lock(scene, cam, room, vp, (W, H), canvas)
    log(f'{rid}: Blender camera vs viewProj max error {err:.1e}')

    guides = ctx['cache'] / 'guides'
    guides.mkdir(parents=True, exist_ok=True)
    guide_path = guides / f'{rid}_guide_{ctx["guide_key"]}.png'
    macro_path = guides / f'{rid}_macro_nrm_{ctx["guide_key"]}.exr'
    if ctx['force_guides'] or not guide_path.exists():
        render_guide(scene, ctx['fill'], room, canvas, guide_path)
    if ctx['force_guides'] or not macro_path.exists():
        render_macro(scene, ctx['macro_mat'], room, (W, H), macro_path)
    n_cam, geom, n_world = camera_normals(read_rgba(macro_path), s, u, f)
    check_macro(rid, n_cam, n_world, geom)
    if ctx['skip_nb3']:
        return None

    nb3 = ctx['nb3']
    lit_path, k_lit = nb3.run(rid, 'lit', LIT_PROMPT.format(style=SHARED_STYLE, anchor=room_anchor(ctx['priors'], room)),
                              guide_path.read_bytes())
    base_path, k_base = nb3.run(rid, 'base', BASE_PROMPT, lit_path.read_bytes())
    nrm_path, k_nrm = nb3.run(rid, 'nrm', NB3.NORMALS_PROMPT_BASE + NRM_HINT, base_path.read_bytes())

    guide = to_plate(guide_path, canvas, (W, H))[..., :3]
    lit = to_plate(lit_path, canvas, (W, H))[..., :3]
    base_raw = to_plate(base_path, canvas, (W, H))[..., :3]
    nrm_rgb = to_plate(nrm_path, canvas, (W, H))[..., :3]
    lock, leak = {}, {}
    for name, ref, out in (('lit', guide, lit), ('base', lit, base_raw), ('nrm', base_raw, nrm_rgb)):
        lock[name], shifts = lock_shift(ref, out)
        # geometry the pass painted black although its input was not (void growing into the room); the opening
        # drops thin dark lines (mortar joints, crevices) that are legitimate photographic detail
        blacked = geom & (out.max(axis=-1) < BLACK) & (ref.max(axis=-1) >= BLACK)
        blacked = geom & dilate(~dilate(~blacked, LEAK_OPEN_PX), LEAK_OPEN_PX)
        leak[name] = round(float(blacked.sum() / geom.sum()), 6)
        log(f'{rid}: {name} pixel-lock shifts (left, centre, right) {shifts}, geometry painted black {leak[name]:.2%}')
        if lock[name] > LOCK_MAX_SHIFT_PX or leak[name] > VOID_LEAK_MAX:
            raise RuntimeError(f'{rid}: NB3 {name} pass broke the pixel lock (shift {lock[name]} px > {LOCK_MAX_SHIFT_PX} '
                               f'or blackened geometry {leak[name]:.2%} > {VOID_LEAK_MAX:.0%})')

    keep = dilate(geom, 2)[..., None]
    L_lit, L_base, L_torch = split_torch(lit * keep, base_raw * keep)
    gain = round(float(max(L_torch.max(), 1e-4)), 6)
    out = ctx['out']
    paths = {k: out / f'{rid}_{k}.jpg' for k in ('base', 'torch', 'nrm')}
    write_jpeg(paths['base'], linear_to_srgb(L_base), JPEG_Q_COLOR)
    write_jpeg(paths['torch'], linear_to_srgb(np.clip(L_torch / gain, 0.0, 1.0)), JPEG_Q_COLOR)

    rec = srgb_to_linear(read_rgba(paths['base'])[..., :3]) + gain * srgb_to_linear(read_rgba(paths['torch'])[..., :3])
    rmse = float(np.sqrt(np.mean((rec[geom] - L_lit[geom]) ** 2)))
    torch_mean = float(L_torch[geom].mean())
    log(f'{rid}: torchGain {gain}, torch mean {torch_mean:.4f}, reconstruction RMSE {rmse:.5f} (linear)')
    if rmse >= RECON_MAX_RMSE or torch_mean <= 0.002:
        raise RuntimeError(f'{rid}: HDR split check failed (RMSE {rmse:.5f}, torch mean {torch_mean:.5f})')

    nrm_out, nb3_cover = fuse_normals(n_cam, geom, nrm_rgb)
    write_jpeg(paths['nrm'], nrm_out, JPEG_Q_NRM)
    log(f'{rid}: fused normals (NB3 detail on {nb3_cover:.1%} of geometry)')

    r6 = lambda v: [round(float(x), 6) + 0.0 for x in v]   # + 0.0 folds −0.0
    rel = lambda p: Path(os.path.relpath(p, ctx['bundle'])).as_posix()
    return dict(
        roomId=rid, width=W, height=H,
        base=rel(paths['base']), torch=rel(paths['torch']), nrm=rel(paths['nrm']),
        torchGain=gain,
        camera2d=dict(eye=r6(c['pos']), target=r6(c['target']), up=r6(WORLD_UP), fovDeg=float(c['fovDeg']),
                      aspect=W / H, near=NEAR, far=FAR, camRight=r6(s), camUp=r6(u), camBack=r6(-f),
                      viewProj=[round(float(x), 9) + 0.0 for x in vp.T.ravel()]),
        stats=dict(reconstructRmseLinear=round(rmse, 6), torchMeanLinear=round(torch_mean, 6),
                   torchMaxLinear=round(float(L_torch.max()), 6), lockShiftPx=lock, voidLeak=leak),
        sources=dict(guide=ctx['guide_key'], lit=k_lit, base=k_base, nrm=k_nrm),
    )


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--priors', required=True)
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--out', default=None, help='plate JPEG dir (default <bundle>/plates)')
    ap.add_argument('--cache', default=None, help='guide + raw NB3 cache (default <scene>/assets/nb3_cache)')
    ap.add_argument('--width', type=int, default=2048)
    ap.add_argument('--height', type=int, default=1152)
    ap.add_argument('--nb3-canvas', default='2720x1530', help='NB3 2K output size for the plate aspect (16:9 → 2720x1530)')
    ap.add_argument('--rooms', default=None, help='comma-separated room ids (default: all)')
    ap.add_argument('--skip-nb3', action='store_true', help='render and check guides only; no API calls')
    ap.add_argument('--force-guides', action='store_true')
    ap.add_argument('--force-nb3', action='store_true')
    ap.add_argument('--env-dir', default=None, help='directory holding the .env with GEMINI_API_KEY')
    args = ap.parse_args(argv)

    priors_path = Path(args.priors).resolve()
    bundle = Path(args.bundle).resolve()
    out = Path(args.out).resolve() if args.out else bundle / 'plates'
    cache = Path(args.cache).resolve() if args.cache else priors_path.parent / 'assets' / 'nb3_cache'
    W, H = args.width, args.height
    Wc, Hc = (int(v) for v in args.nb3_canvas.lower().split('x'))
    if (Wc * H) % Hc or (Wc * H // Hc - W) % 2 or Wc * H // Hc < W:
        raise SystemExit(f'--nb3-canvas {Wc}x{Hc} must scale to height {H} with an even, non-negative crop to width {W}')
    g = math.gcd(W, H)

    priors_raw = priors_path.read_bytes()
    art_raw = (bundle / 'art_manifest.json').read_bytes()
    priors, art = json.loads(priors_raw), json.loads(art_raw)
    priors_sha, art_sha = sha256(priors_raw), sha256(art_raw)
    if art.get('priorsSha256') != priors_sha:
        raise SystemExit('art_manifest.json was built from another scene_priors.json — rerun tools/build_priors_blender.py')
    rooms = priors['rooms']
    if args.rooms:
        wanted = args.rooms.split(',')
        unknown = set(wanted) - {r['id'] for r in rooms}
        if unknown:
            raise SystemExit(f'unknown room ids: {sorted(unknown)}')
        rooms = [r for r in rooms if r['id'] in wanted]
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    cam, fill, macro_mat = build_scene(priors, art, bundle)
    guide_key = sha256(json.dumps(dict(priors=priors_sha, art=art_sha, plate=[W, H], canvas=[Wc, Hc], guide=GUIDE,
                                       macroSamples=MACRO_SAMPLES), sort_keys=True))[:16]
    ctx = dict(scene=scene, cam=cam, fill=fill, macro_mat=macro_mat, priors=priors, bundle=bundle, out=out,
               cache=cache, plate=(W, H), canvas=(Wc, Hc), guide_key=guide_key, skip_nb3=args.skip_nb3,
               force_guides=args.force_guides, nb3=NB3Cache(cache, args.force_nb3, args.env_dir, f'{W // g}:{H // g}'))
    entries = {r['id']: process_room(ctx, r) for r in rooms}
    log(f'NB3 API calls this run: {ctx["nb3"].calls}')
    if args.skip_nb3:
        log(f'guides ready in {cache / "guides"} (--skip-nb3: no plates or manifest written)')
        return
    if len(rooms) != len(priors['rooms']):
        log('subset of rooms processed: plates written, plates_manifest.json left unchanged')
        return
    manifest = dict(
        schemaVersion=1,
        sceneId=priors.get('id'),
        generator='tools/build_pop_nb3_plates.py',
        blender=bpy.app.version_string.split(' ')[0],
        model=NB3.MODEL,
        priors=priors_path.name,
        priorsSha256=priors_sha,
        artManifestSha256=art_sha,
        format=dict(
            base='sRGB JPEG, upright top-row-first (v=0 top), torches-OFF energy-conserving base plate',
            torch='sRGB JPEG, upright top-row-first, additive linear-HDR torch layer scaled by torchGain: '
                  'lin(lit) = lin(base) + flicker * torchGain * lin(torch)',
            nrm='standard OpenGL camera-space normal JPEG, upright top-row-first: n_cam = normalize(rgb*2 - 1), '
                '+X=camRight, +Y=camUp, +Z=camBack (Macro-Anchored RNM fused)',
            projection='column-major 4x4 WebGPU viewProj (NDC z in [0, 1]); '
                       'plateUV = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)',
            transfer='iec-srgb',
        ),
        rooms=entries,
    )
    path = bundle / 'plates_manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    log(f'wrote {path.name} ({len(entries)} rooms) and {3 * len(entries)} plates in {out}')


if __name__ == '__main__':
    try:
        main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
