"""tools/build_pop_nb3_plates.py — scene_priors.json + art bundle → Nano Banana 3 photoreal room plates (headless Blender 5.3+).

    /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_pop_nb3_plates.py -- \
        --priors scenes/04-pop-dungeon/scene_priors.json --bundle scenes/04-pop-dungeon/bundle \
        [--out <bundle>/plates] [--cache <scene>/assets/nb3_cache] [--width 2048 --height 1152] \
        [--rooms room_01_entry,...] [--skip-nb3] [--force-guides] [--force-nb3 [room_03_chasm,...]] [--env-dir DIR] \
        [--preview] [--style-ref IMAGE]

Per room of scene_priors.json (wiki/live_world_v2.md §1 — no room coordinate is typed here):

  1. Blender renders (0-bounce Cycles, alpha = coverage) of the STATIC, non-cutaway art meshes only (art_manifest.json
     dynamic=false, cutaway=false: no gate, loose tiles, pressure plate, front walls, Prince or flame geometry, so
     nothing that moves at runtime is baked into a plate) from the room's exact camera2d pose (vertical-FOV lock,
     camera_rig.js near/far):
       sem        flat emission colour per art material (GUIDE palette), no textures, no lights; canvas size.
       depth      Camera View Z depth (32-bit EXR); canvas size.
       macro_nrm  world normals at plate size (alpha = geometry mask), rotated into camera space with the
                  camera2d basis.
       sconce_mask the visible torch-sconce silhouettes at plate size (sconce meshes, everything else a holdout).
     guide (compose_semantic_guide, NumPy) is the TEXTURELESS colour-coded layout + depth guide NB3 repaints: the
     semantic colours shaded by a front-to-back depth ramp, a local cavity term (recessed bays, vaults and the
     window read darker) and blurred macro-normal clay shading (stone bevels and joints vanish), charcoal linework
     on depth discontinuities and material boundaries, a soft warm cue around each torch.pos, the sconce silhouettes
     in charcoal on top, and an exactly black outer void. No brick or texture is drawn, so NB3 composes the stone
     itself instead of tracing a tiled pattern. The guides are rendered at NB3's own output size (--nb3-canvas,
     2720x1530 for 2K 16:9; same vertical FOV) so NB3 never resamples them; the plate is a uniform downscale
     (+ centred crop if the canvas is wider), exact by camera math.
     Built-in checks: room bounds projected through Blender's camera match the manifest viewProj (< 1e-5),
     and the macro normals face the camera with the floor below the ceiling (no axis or row flips).
     The renders are cached under a fingerprint of the priors, the art manifest, the bytes of every static mesh and
     its PBR maps, the plate/canvas size and the guide settings (GUIDE, incl. its mode), so any geometry edit
     re-renders them.
  2. Three cached Nano Banana 3 passes per room (content-addressed by model, prompt and input bytes; reruns cost $0):
       lit ← guide (photo-first 35mm still)   base ← lit (torches off)   nrm ← base (camera-space normals)
     The first room of scene_priors.json is the style anchor: every other room's lit pass also receives the anchor's
     lit output (or --style-ref) as a second image to match its film stock, materials and grade (the reference's
     bytes are part of the cache key; sources.styleRef records the anchor's lit key).
     Each pass is checked as soon as it returns, before the next one is paid for: frame lock against its input in
     three horizontal windows (lockShiftPx; lit ← guide compares lightly blurred log-luminance edges so painted stone
     grain does not dominate the textureless guide), no geometry painted void (voidLeak), and every sconce still on its
     projected torch anchor where the live flame is drawn (sconceAnchorScore: the sconce silhouette matched against
     dark iron in lit/base and normal relief in nrm, locally, because a moved cup leaves the masonry locked; nrm is
     scored relative to the same score on the Cycles macro normals, where a column edge in the search window can
     already outscore a small sconce).
     A rejected pass aborts the build with nothing published; re-roll it with --force-nb3 <roomId>.
  3. Linear-HDR split (IEC sRGB): torch = smoothstep-gated max(0, lin(lit) − lin(base)), base = lin(lit) − torch,
     so lin(base.jpg) + flicker · torchGain · lin(torch.jpg) reconstructs lit at flicker 1 (checked after the
     JPEG round trip).
  4. Macro-anchored RNM fusion (harness/lib/nano_banana_3.py) of NB3's micro-normals onto the macro normals,
     written as standard OpenGL camera-space RGB (+X camRight, +Y camUp, +Z camBack).
  5. Publishing: every room's JPEGs are written to <cache>/staging and validated (split RMSE after the JPEG round
     trip, size) first. Only when all built rooms pass are they copied into <bundle>/plates under content-hashed
     names (<roomId>_<layer>_<sha256[:16]>.jpg, which no older manifest can point at with other bytes), and
     plates_manifest.json (tracked; entries carry each JPEG's path and sha256) is switched in one atomic rename once
     every file it lists is verified on disk. An interrupted publish therefore leaves the previous manifest and its
     files intact; JPEGs no manifest references any more are pruned after the switch. A --rooms build keeps the other
     rooms' entries and is refused unless they were built from the same guide fingerprint and their JPEGs are on
     disk with the recorded sha256. plates/*.jpg and the cache are gitignored. Builds that publish are serialised by an
     fcntl.flock on <out>/.plates_build.lock, held from reading the previous manifest to the last prune; each run
     stages in its own temporary directory.
     --preview publishes only the rooms built now, to <out>/preview/plates_manifest.json (+ its JPEGs, paths relative
     to it; load with pop_live.html?plates=<url>), never touching the live manifest; the raw NB3 outputs land in the
     shared cache, so the later live build reuses them for $0. A live publish removes <out>/preview.

Orientation: Blender pixel buffers are bottom-row-first and plates are saved from them unflipped, so every JPEG
is upright (file row 0 = top of frame = plateUV.v 0, plateUV = (ndc.x/2 + 0.5, 0.5 − ndc.y/2)). The art
bundle's maps are stored rows-flipped (art_manifest.json format.orientation: file row 0 = v 0), so they are
flipped back once on load and sample natively in Blender (OpenGL normal maps, no green-channel tricks).

Security: GEMINI_API_KEY comes from the environment or a .env (repo root, else the main checkout of a git
worktree); it is never printed, logged, cached or written, and authenticated requests refuse redirects.
"""

import argparse
import base64
import contextlib
import fcntl
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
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
LOCK_SEARCH_PX = 64                 # textureless-guide lock search window (canvas px); see lock_shift
BLACK = 0.03                        # sRGB max-channel level counted as void black
VOID_LEAK_MAX = 0.01                # max share of geometry pixels a pass may paint black ...
LEAK_OPEN_PX = 3                    # ... in regions wider than 2 * 3 + 1 px
RECON_MAX_RMSE = 0.008              # linear, after the JPEG round trip
SCONCE_MATERIAL = 'iron_gate'       # tools/build_priors_blender.py IRON: the forged-iron set every torch sconce is built from
CUP_DROP_M = 0.13                   # sconce cup rim sits this far below torch.pos (build_priors_blender.py build_sconces)
FLANK_TOL_M = 0.12                  # a torch this close to a column's side edge hangs on the column's flank
ANCHOR_MIN_SCORE = 0.65             # sconce silhouette score at its projected anchor / best score within the search
ANCHOR_SEARCH_PX = 64               # ± search radius around each projected sconce (plate px at 1152 px plate height)
JPEG_Q_COLOR, JPEG_Q_NRM = 93, 94

# Guide look. Hashed into the guide cache key, so any change re-renders the guides (and re-runs NB3).
GUIDE = dict(
    mode='semantic-depth-edge-v1',
    sem_samples=8,                     # sem + depth renders (0 bounces, flat emission)
    palette=dict(                      # sRGB semantic legend (named in LIT_PROMPT); other materials: default_color
        stone_floor=(0.62, 0.50, 0.34), stone_wall=(0.36, 0.38, 0.44), stone_pillar=(0.58, 0.56, 0.50),
        wood_lintel=(0.48, 0.26, 0.14), iron_gate=(0.07, 0.08, 0.09), iron_spikes=(0.14, 0.16, 0.20)),
    default_color=(0.50, 0.50, 0.50),
    depth_ramp=(1.04, 0.80),           # shade at the nearest / farthest geometry (2nd / 98th depth percentile)
    cavity_radius=0.06, cavity_m=0.5, cavity_gain=0.25,  # darken depth below its masked mean within radius·H px
    macro_smooth_px=16, clay=(0.84, 0.12, 0.08),          # shade c0 + c1·n_cam.z + c2·n_cam.y on blurred macro normals
    depth_edge_m=0.08,                 # |second difference| of the opened depth (a step or crease, not a slope)
    sem_edge=0.08, edge_strength=0.45, edge_color=(0.10, 0.10, 0.11),
    torch_radius_m=1.6, torch_tint=(1.30, 1.02, 0.70),
    sconce_color=(0.05, 0.05, 0.06),
)
MACRO_SAMPLES = 16

LIT_PROMPT = (
    "Image 1 is not a photograph and not a texture to trace: it is a textureless, colour-coded 3D layout and depth "
    "guide of a side-on cutaway cross-section through an ancient Persian palace dungeon, rendered from the exact final "
    "camera. Its flat colours only label materials: warm ochre = stone floors, terrace and pit edges; cool slate grey "
    "= walls, vaulted ceiling and arch surrounds; pale limestone = columns, corbels and jambs; warm brown = heavy "
    "timber; near-black charcoal = forged iron (wall sconces, window grate bars, iron straps); dark steel = iron "
    "spikes. Darker shading marks recesses and depth, thin dark lines mark architectural edges, a soft warm glow marks "
    "where each torch burns, and pure black (#000000) is the empty outer void around the cross-section. "
    "Generate an authentic 35mm cinema film still of exactly this space: this room has {anchor}. Hand-cut, irregular "
    "sandstone ashlar of varied block sizes and course heights, with worn, crumbling lime-plaster patches, chipped "
    "corners, hairline cracks, damp grime and mineral staining near the floor, and black soot streaks rising above "
    "every iron sconce; absolutely no uniform tiled brick grid and no repeating wallpaper pattern. Heavy vaulted "
    "ceiling ribs, corbelled stonework carrying weathered timber, deep dark recessed arch bays in the back wall for "
    "photographic depth. Cool blue-slate moonlight falls through the high barred window grate in the back wall and "
    "contrasts with warm amber-orange torchlight pooling on the stone around each wall sconce. Subtle static details: "
    "iron wall rings and short chains on the back-wall stone, small scattered pebbles and rubble along the wall bases. "
    "Real film grain, natural photographic exposure and falloff. Hard locks: exact 1:1 framing and perspective; every "
    "structural silhouette stays at exactly the same pixel position and size (walkable floors, terrace ledges, column "
    "edges, doorway and arch openings, the underside of any timber lintel, pit edges and spikes, back-wall bays and "
    "the window, and every iron sconce cup exactly where the guide's charcoal sconce sits); do not move, crop, zoom, "
    "reframe, add or remove any architecture. No flames or fire in the sconce cups: each cup is dark unlit forged "
    "iron with only a warm glow on the surrounding stone. Do not add gates, bars, doors, planks, bridges or floor tiles "
    "into any empty opening or gap. Pure solid black (#000000) only where the guide is pure black; the cut front faces "
    "of the floor slab, terrace and ceiling stay solid stone out to the frame edges at their full height; the deepest "
    "interior shadows stay readable dark slate and charcoal, never pure black. No people or characters, no text, HUD "
    "or UI, no vignette and no letterbox bars."
)
STYLE_CHAIN_CLAUSE = (
    " Image 2 is an approved finished still from this same dungeon (another room, or an earlier take of this one): "
    "match its exact 35mm film stock "
    "and grain, its sandstone and lime-plaster material language, its colour grading and its torchlight / moonlight "
    "balance, but take all architecture, layout and framing strictly from Image 1 and never copy Image 2's layout."
)
BASE_PROMPT = (
    "Turn OFF every wall torch: remove all warm orange and amber torchlight and warm glow from every surface, keeping "
    "every stone, crack, mortar joint, sconce and architectural edge 100% pixel-identical to the input (same position, "
    "size, perspective and framing). Relight uniformly with dim, cool slate-blue indirect ambient moonlight bounce so "
    "all stone detail remains clearly legible, with no crushed pure-black shadows inside the dungeon. Pure black only "
    "where the input is already pure black; add no objects, gates, flames or people."
)
NRM_HINT = (
    " Ancient dungeon interior of irregular hand-cut sandstone ashlar and worn lime plaster, beveled flagstones, "
    "vaulted ceiling ribs, stone corbels, recessed arched back-wall bays, a high barred window grate, a chamfered "
    "timber lintel, columns and iron wall sconces; render the solid black outer void outside the dungeon "
    "cross-section as pure black (0, 0, 0)."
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


def nb3_payloads(data, prompt, aspect, style_ref=None):
    """Request bodies, tried in order while the API answers HTTP 400 (schema rejection). Input: the source image,
    then the optional style reference image, then the prompt."""
    def image(b):
        return dict(type='image', mime_type=image_info(b)[1], data=base64.b64encode(b).decode('ascii'))
    base = dict(model=NB3.MODEL, input=[image(data)] + ([image(style_ref)] if style_ref else [])
                + [dict(type='text', text=prompt)])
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


def call_nb3(key, data, prompt, aspect, style_ref=None):
    opener = urllib.request.build_opener(NoRedirect())
    rejected = []
    for body in nb3_payloads(data, prompt, aspect, style_ref):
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
    """Content-addressed raw NB3 outputs: <cache>/<roomId>_<pass>_<key>.{png,jpg} + .meta.json (never the API key).
    The key covers model, pass, prompt, source bytes and the style reference's bytes (when one is sent).
    force: True (re-roll every pass) or a set of room ids to re-roll."""

    def __init__(self, root, force, env_dir, aspect):
        self.root, self.force, self.env_dir, self.aspect = root, force, env_dir, aspect
        self.key = None
        self.calls = 0

    def run(self, room_id, pass_name, prompt, src, style_ref=None):
        style = f'|style:{sha256(style_ref)}' if style_ref else ''
        key = sha256(f'{NB3.MODEL}|{pass_name}|{prompt}|{sha256(src)}{style}')[:16]
        stem = f'{room_id}_{pass_name}_{key}'
        hits = sorted(p for p in self.root.glob(stem + '.*') if p.suffix in ('.png', '.jpg'))
        if hits and not (self.force is True or room_id in self.force):
            log(f'{room_id} {pass_name}: cache hit {hits[0].name}')
            return hits[0], key
        if self.key is None:
            self.key = load_api_key(self.env_dir)
        log(f'{room_id} {pass_name}: calling {NB3.MODEL} ({NB3_SIZE}{", + style reference" if style_ref else ""})')
        t0 = time.time()
        data = call_nb3(self.key, src, prompt, self.aspect, style_ref)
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
        if style_ref:
            meta['styleRefSha256'] = sha256(style_ref)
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
    bits.extend(flank_sconces(priors, rid, solids))
    bits.append('pointed Persian archways, fluted columns and forged-iron wall sconces')
    return '; '.join(bits)


def flank_sconces(priors, rid, solids):
    """A torch on a column's side edge gets its sconce cup centred on that edge (build_priors_blender.py casts the
    sconce onto the column face it touches), so the guide shows only the half of the cup that peeks out past the
    column. NB3 tends to complete it into a full sconce out on the open wall, off the live flame at torch.pos, so
    such sconces are called out explicitly."""
    ordinal = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth')
    columns = [s for s in solids if s['material'] == 'stone_pillar']
    torches = sorted((t for t in priors.get('torches', []) if t['roomId'] == rid), key=lambda t: t['pos'][0])
    out = []
    for i, t in enumerate(torches):
        x, y = t['pos'][0], t['pos'][1]
        for s in columns:
            for side, edge in (('left', s['min'][0]), ('right', s['max'][0])):
                if s['min'][1] <= y <= s['max'][1] and abs(x - edge) <= FLANK_TOL_M:
                    out.append(f'the {ordinal[i]} wall sconce from the left is half hidden behind the column beside '
                               f'it: its small unlit iron cup is centred on the column\'s {side} edge, so only the '
                               f'{side} half of the cup peeks out past that edge, exactly as in the guide (keep it half '
                               f'hidden at that exact pixel position: do not complete it into a full cup, add an arm '
                               f'or move it out onto the open wall)')
    return out


# ───────────────────────────── Blender scene ─────────────────────────────

def load_hmesh(path):
    buf = path.read_bytes()
    magic, ver, nv, nt = struct.unpack_from('<4sIII', buf)
    if magic != b'HMSH' or ver != 1 or len(buf) != 16 + nv * 48 + nt * 12:
        raise RuntimeError(f'{path.name}: not an HMSH v1 file of the declared size')
    V = np.frombuffer(buf, '<f4', nv * 12, 16).reshape(nv, 12)
    I = np.frombuffer(buf, '<u4', nt * 3, 16 + nv * 48).reshape(nt, 3)
    return V, I


def emission_material(name, color_socket_fn):
    """Unlit material whose emission colour comes from color_socket_fn(node_tree) (strength 1)."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    emi = nt.nodes.new('ShaderNodeEmission')
    emi.inputs['Strength'].default_value = 1.0
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(color_socket_fn(nt), emi.inputs['Color'])
    nt.links.new(emi.outputs['Emission'], out.inputs['Surface'])
    return mat


def semantic_material(art_material):
    """Flat GUIDE palette colour; emitted linear so the Standard-view sRGB PNG holds the palette value itself."""
    srgb = GUIDE['palette'].get(art_material, GUIDE['default_color'])

    def color(nt):
        rgb = nt.nodes.new('ShaderNodeRGB')
        rgb.outputs['Color'].default_value = (*srgb_to_linear(np.asarray(srgb)).tolist(), 1.0)
        return rgb.outputs['Color']
    return emission_material(f'sem_{art_material}', color)


def depth_material():
    """Emission = camera View Z depth in metres (read from a 32-bit EXR)."""
    return emission_material('view_z_depth', lambda nt: nt.nodes.new('ShaderNodeCameraData').outputs['View Z Depth'])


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


def static_meshes(art):
    """The art meshes a plate may show: never dynamic (gate, loose tiles, plate) nor cutaway (front walls)."""
    return [m for m in art['meshes'] if not m['dynamic'] and not m['cutaway']]


def static_inputs_sha(art, bundle):
    """sha256 over every bundle file the guide, macro and sconce renders read (static meshes + their PBR maps), so a
    geometry or texture edit that keeps art_manifest.json unchanged still invalidates the guides and the NB3 chain."""
    statics = static_meshes(art)
    files = sorted({m['file'] for m in statics} |
                   {art['materials'][m['material']][k] for m in statics for k in ('alb', 'orm', 'nrm')})
    return sha256(''.join(f'{f}\0{sha256((bundle / f).read_bytes())}\n' for f in files))


def build_scene(art, bundle):
    scene = bpy.context.scene
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    world = bpy.data.worlds.new('void')
    bg = world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (0, 0, 0, 1)
    bg.inputs['Strength'].default_value = 0.0
    scene.world = world

    statics = static_meshes(art)
    mats = {}
    for m in statics:
        if m['material'] not in mats:
            mats[m['material']] = semantic_material(m['material'])
        V, I = load_hmesh(bundle / m['file'])
        if (len(V), len(I)) != (m['nv'], m['nt']):
            raise RuntimeError(f'{m["file"]}: nv/nt differ from art_manifest.json')
        me = bpy.data.meshes.new(m['id'])
        me.from_pydata(V[:, :3].tolist(), [], I.tolist())
        me.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.ascontiguousarray(V[I.ravel(), 6:8]).ravel())
        me.shade_smooth()
        me.normals_split_custom_set_from_vertices(V[:, 3:6].tolist())
        me.materials.append(mats[m['material']])
        ob = bpy.data.objects.new(m['id'], me)
        ob['art_material'] = m['material']
        scene.collection.objects.link(ob)
    log(f'loaded {len(statics)} static meshes: {", ".join(m["id"] for m in statics)} '
        f'(excluded: {", ".join(m["id"] for m in art["meshes"] if m["dynamic"] or m["cutaway"])})')

    cam = bpy.data.objects.new('camera2d', bpy.data.cameras.new('camera2d'))
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam, macro_normal_material(), depth_material()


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


def render_flat(scene, override, wh, path, samples, exr, holdout=None):
    """0-bounce Cycles render of emission-only materials, transparent film (alpha = coverage), Standard view
    transform: a 32-bit EXR (scene-linear values as emitted) or an 8-bit RGBA PNG. override: view-layer material
    override (None keeps every mesh's semantic material); holdout(ob) → that mesh is cut out but still occludes."""
    r, cy = scene.render, scene.cycles
    r.engine = 'CYCLES'
    cy.device = 'CPU'
    cy.samples = samples
    cy.use_denoising = False
    cy.max_bounces = 0
    cy.seed = 0
    r.resolution_x, r.resolution_y = wh
    r.resolution_percentage = 100
    r.film_transparent = True
    r.dither_intensity = 0.0
    vs = scene.view_settings
    vs.view_transform, vs.look, vs.exposure, vs.gamma = 'Standard', 'None', 0.0, 1.0
    scene.view_layers[0].material_override = override
    meshes = [ob for ob in scene.objects if ob.type == 'MESH']
    for ob in meshes:
        ob.is_holdout = bool(holdout and holdout(ob))
    im = r.image_settings
    if exr:
        im.file_format, im.color_mode, im.color_depth, im.exr_codec = 'OPEN_EXR', 'RGBA', '32', 'ZIP'
    else:
        im.file_format, im.color_mode, im.color_depth, im.compression = 'PNG', 'RGBA', '8', 15
    t0 = time.time()
    try:
        render(scene, path)
    finally:
        scene.view_layers[0].material_override = None
        for ob in meshes:
            ob.is_holdout = False
    log(f'rendered {path.name} {wh[0]}x{wh[1]} in {time.time() - t0:.1f} s')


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


def write_image(path, rgb, quality=None):
    """Writes a bottom-row-first buffer unflipped → upright JPEG (quality given) or PNG (file row 0 = top of frame)."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(path.stem, w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(rgb, 0, 1)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = 'JPEG' if quality else 'PNG'
    img.save(filepath=str(path), **(dict(quality=quality) if quality else {}))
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


def phase_shift(a, b, whiten=True, max_shift=None):
    """Integer (dx, dy) that b must move by to register onto a: Hann-windowed phase correlation, or (whiten=False)
    plain cross-correlation, which weights frequencies by the energy both images share, searched within ±max_shift."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.rfft2((a - a.mean()) * win), np.fft.rfft2((b - b.mean()) * win)
    R = A * np.conj(B)
    r = np.fft.fftshift(np.fft.irfft2(R / np.maximum(np.abs(R), 1e-12) if whiten else R, s=a.shape))
    cy, cx = a.shape[0] // 2, a.shape[1] // 2   # lag 0 after fftshift
    y0, x0 = (max(c - max_shift, 0) if max_shift else 0 for c in (cy, cx))
    sub = r[y0:cy + max_shift + 1, x0:cx + max_shift + 1] if max_shift else r
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int(ix + x0 - cx), int(cy - iy - y0)   # bottom-row-first buffers: report image-down as +y


def lock_shift(ref_rgb, out_rgb, smooth_r=0):
    """Max |shift| (px) of out vs ref over left / centre / right thirds, on log-luminance gradient magnitude:
    a translation shows in all three windows, a horizontal stretch as opposite shifts at the edges. smooth_r > 0 marks a
    textureless reference (the guide): the log-luminance is box-blurred first and plain cross-correlation is searched
    within ±LOCK_SEARCH_PX. Whitening would weight the output's painted texture (absent from the guide) as much as
    the shared architecture, and an unbounded plain search aliases repeated jambs / pillars a bay apart; a shift
    beyond the window still reports > LOCK_MAX_SHIFT_PX (no false pass)."""
    def edges(rgb):
        l = np.log(luma(rgb) + 0.02)
        if smooth_r:
            l = box_mean(l, smooth_r)
        gy, gx = np.gradient(l)
        return np.hypot(gx, gy)
    ea, eb = edges(ref_rgb), edges(out_rgb)
    third = ea.shape[1] // 3
    shifts = [phase_shift(ea[:, i * third:(i + 1) * third], eb[:, i * third:(i + 1) * third], whiten=not smooth_r,
                          max_shift=LOCK_SEARCH_PX if smooth_r else None) for i in range(3)]
    return max(max(abs(dx), abs(dy)) for dx, dy in shifts), shifts


def box_mean(a, r):
    """Mean over a (2r+1)² window (edge-padded integral image)."""
    k = 2 * r + 1
    p = np.pad(np.pad(a.astype(np.float64), r, mode='edge'), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]) / (k * k)


def filter3(a, fn):
    """3x3 min / max filter (fn = np.min / np.max), edge-padded."""
    p = np.pad(a, 1, mode='edge')
    return fn([p[dy:dy + a.shape[0], dx:dx + a.shape[1]] for dy in range(3) for dx in range(3)], axis=0)


def compose_semantic_guide(sem, depth_rgba, n_cam, sconce, torches):
    """Textureless layout + depth guide (all inputs canvas-size, bottom-row-first): flat semantic colours × a
    front-to-back depth ramp × a local cavity term × blurred macro-normal clay shading × a warm cue around each torch,
    charcoal lines on depth steps / creases and material boundaries, charcoal sconce silhouettes on top, the void
    exactly black. sem: RGBA semantic render (straight alpha = coverage); depth_rgba: premultiplied View Z EXR;
    n_cam: camera-space unit normals; sconce: sconce coverage; torches: [(col, row, radius_px)] bottom-row-first."""
    G = GUIDE
    cover = np.clip(sem[..., 3], 0.0, 1.0)
    geom = cover > 0.5
    H, W = geom.shape
    raw = np.where(geom, depth_rgba[..., 0] / np.maximum(depth_rgba[..., 3], 1e-6), 0.0)
    d0, d1 = (float(v) for v in np.percentile(raw[geom], (2, 98)))
    # opening (min then max) drops deep slits under 3 px (stone joints seen down to the core); recesses survive
    depth = filter3(filter3(np.where(geom, raw, d1), np.min), np.max)
    inner = geom & ~dilate(~geom, 3)       # edges only inside geometry: no outline against the void
    d2 = np.zeros_like(depth)
    d2[1:-1] = np.abs(depth[2:] - 2 * depth[1:-1] + depth[:-2])
    d2[:, 1:-1] = np.maximum(d2[:, 1:-1], np.abs(depth[:, 2:] - 2 * depth[:, 1:-1] + depth[:, :-2]))
    col = sem[..., :3].astype(np.float64)
    ds = np.zeros((H, W))
    ds[1:] = np.abs(col[1:] - col[:-1]).sum(-1)
    ds[:, 1:] = np.maximum(ds[:, 1:], np.abs(col[:, 1:] - col[:, :-1]).sum(-1))
    edge = (((d2 > G['depth_edge_m']) | (ds > G['sem_edge'])) & inner).astype(np.float64)

    near, far = G['depth_ramp']
    shade = near + (far - near) * np.clip((depth - d0) / max(d1 - d0, 1e-3), 0.0, 1.0)
    r = max(1, int(round(G['cavity_radius'] * H)))
    g = geom.astype(np.float64)
    local = box_mean(depth * g, r) / np.maximum(box_mean(g, r), 1e-6)
    shade *= 1.0 - G['cavity_gain'] * np.clip((depth - local) / G['cavity_m'], 0.0, 1.0)
    n = np.stack([box_mean(n_cam[..., i], G['macro_smooth_px']) for i in range(3)], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    c0, c1, c2 = G['clay']
    shade *= c0 + c1 * n[..., 2] + c2 * n[..., 1]
    col *= shade[..., None]

    tint = np.asarray(G['torch_tint']) - 1.0
    for cx, cy, rad in torches:
        x0, x1 = max(int(cx - 2.5 * rad), 0), min(int(cx + 2.5 * rad) + 1, W)
        y0, y1 = max(int(cy - 2.5 * rad), 0), min(int(cy + 2.5 * rad) + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        w = np.exp(-2.0 * ((xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2) / (rad * rad))
        col[y0:y1, x0:x1] *= 1.0 + w[..., None] * tint

    k = G['edge_strength'] * edge[..., None]
    col = col * (1.0 - k) + np.asarray(G['edge_color']) * k
    m = np.clip(sconce, 0.0, 1.0)[..., None]
    col = col * (1.0 - m) + np.asarray(G['sconce_color']) * m
    return np.clip(col * cover[..., None], 0.0, 1.0).astype(np.float32)


def torch_cues(priors, room, vp, eye, f, canvas_wh):
    """(col, row, radius_px) per room torch on the bottom-row-first canvas: its projected position and the projected
    size of GUIDE torch_radius_m at its view depth."""
    Wc, Hc = canvas_wh
    focal = 0.5 * Hc / math.tan(math.radians(room['camera2d']['fovDeg']) / 2)
    out = []
    for t in priors.get('torches', []):
        if t['roomId'] == room['id']:
            clip = vp @ np.array([*t['pos'], 1.0])
            ndc = clip[:3] / clip[3]
            z = float((np.asarray(t['pos']) - np.asarray(eye)) @ f)
            out.append(((ndc[0] * 0.5 + 0.5) * Wc, (ndc[1] * 0.5 + 0.5) * Hc, GUIDE['torch_radius_m'] * focal / z))
    return out


def iron_darkness(rgb):
    """How much darker each pixel is than its 31 px neighbourhood: forged iron against torch-lit stone → ~1."""
    L = luma(srgb_to_linear(rgb)).astype(np.float64)
    return np.clip(1.0 - L / (box_mean(L, 15) + 1e-4), 0.0, 1.0)


def decode_nb3_normals(nrm_rgb):
    """NB3 normal-pass RGB → unit vectors (inverted-R prompt contract of harness/lib/nano_banana_3.py)."""
    n = np.stack([1.0 - 2.0 * nrm_rgb[..., 0], 2.0 * nrm_rgb[..., 1] - 1.0, 2.0 * nrm_rgb[..., 2] - 1.0], axis=-1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)


def normal_relief(nrm_rgb):
    """NB3 normal-pass RGB → relief (see relief)."""
    return relief(decode_nb3_normals(nrm_rgb))


def relief(n):
    """1 − cos between each unit normal and its 31 px neighbourhood mean: fixtures standing off the wall → high."""
    mu = np.stack([box_mean(n[..., i], 15) for i in range(3)], axis=-1)
    mu /= np.maximum(np.linalg.norm(mu, axis=-1, keepdims=True), 1e-6)
    return np.clip(1.0 - (n * mu).sum(axis=-1), 0.0, 1.0)


def sconce_anchors(priors, room, vp, plate_wh):
    """(torchId, x, y) of each room torch's sconce cup rim in top-first plate pixels, through the manifest viewProj."""
    W, H = plate_wh
    out = []
    for t in priors.get('torches', []):
        if t['roomId'] == room['id']:
            x, y, z = t['pos']
            clip = vp @ np.array([x, y, z - CUP_DROP_M, 1.0])
            ndc = clip[:3] / clip[3]
            out.append((t['id'], (ndc[0] * 0.5 + 0.5) * W, (0.5 - ndc[1] * 0.5) * H))
    return out


def anchor_scores(sconces, feature, anchors):
    """Per torch: mean feature over its projected sconce silhouette (the rendered sconce mask in a box hanging from the
    cup rim) as a fraction of the best mean over shifts within ±ANCHOR_SEARCH_PX, and that best shift. ≈1 when the
    painted sconce sits on the silhouette; ≪1 when NB3 moved it, even if the surrounding masonry stayed locked.
    Both maps are top-first."""
    H = sconces.shape[0]
    sr, bx, up, down = (int(round(v * H / 1152)) for v in (ANCHOR_SEARCH_PX, 48, 24, 72))
    f = np.pad(feature.astype(np.float32), sr)
    sh = np.arange(-sr, sr + 1)
    out = {}
    for tid, x, y in anchors:
        x0, y0 = max(int(round(x)) - bx, 0), max(int(round(y)) - up, 0)
        ys, xs = np.nonzero(sconces[y0:int(round(y)) + down, x0:int(round(x)) + bx])
        if len(ys) < 20:
            raise RuntimeError(f'{tid}: no sconce visible at its projected cup ({x:.0f}, {y:.0f}) — check art/priors')
        ys, xs = ys + y0 + sr, xs + x0 + sr
        vals = np.array([f[ys[None, :] + dy, xs[None, :] + sh[:, None]].mean(axis=1) for dy in sh])
        iy, ix = np.unravel_index(int(np.argmax(vals)), vals.shape)
        out[tid] = (float(vals[sr, sr] / max(float(vals.max()), 1e-6)), (int(sh[ix]), int(sh[iy])))
    return out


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
    n_nb3 = decode_nb3_normals(nrm_rgb)
    valid = (nrm_rgb.max(axis=-1) > 0.03) & geom
    fused = NB3.fuse_macro_with_nb3_normals(n_cam, n_nb3, valid_mask=valid, detail_sigma_px=12.0, detail_gain=1.0,
                                            auto_flip_x=True, camera_space_z_floor=0.05)
    fused[~geom] = (0.0, 0.0, 1.0)
    return fused * 0.5 + 0.5, float(valid.sum() / max(geom.sum(), 1))


# ───────────────────────────── per room ─────────────────────────────

def validate_pass(rid, name, ref, out, geom, sconces, anchors, feature, truth=None, smooth_r=0):
    """Run right after each NB3 pass, before the next one is paid for: the frame stays locked to the pass input
    (three-window phase correlation), no geometry turns void, and every sconce stays on its projected torch anchor,
    where the live flame is drawn (a local check: a moved cup does not shift the surrounding masonry). truth: the
    per-torch scores of the same feature on perfectly registered ground truth, which the scores are taken relative
    to (capped at 1). smooth_r: log-luminance blur for the lock check (lit ← the textureless guide)."""
    lock, shifts = lock_shift(ref, out, smooth_r)
    blacked = geom & (out.max(axis=-1) < BLACK) & (ref.max(axis=-1) >= BLACK)
    # the opening drops thin dark lines (mortar joints, crevices), which are legitimate photographic detail
    blacked = geom & dilate(~dilate(~blacked, LEAK_OPEN_PX), LEAK_OPEN_PX)
    leak = round(float(blacked.sum() / geom.sum()), 6)
    anchor = anchor_scores(sconces, feature(out)[::-1], anchors)
    if truth:
        anchor = {t: (min(sc / max(truth[t], 1e-3), 1.0), d) for t, (sc, d) in anchor.items()}
    log(f'{rid}: {name} pixel-lock shifts (left, centre, right) {shifts}, geometry painted black {leak:.2%}, sconce '
        'registration ' + ', '.join(f'{t} {sc:.2f} (best shift {d})' for t, (sc, d) in anchor.items()))
    errors = [f'frame shift {lock} px > {LOCK_MAX_SHIFT_PX}'] if lock > LOCK_MAX_SHIFT_PX else []
    errors += [f'blackened geometry {leak:.2%} > {VOID_LEAK_MAX:.0%}'] if leak > VOID_LEAK_MAX else []
    errors += [f'{t} sconce off its torch anchor (score {sc:.2f} < {ANCHOR_MIN_SCORE}, best shift {d} px)'
               for t, (sc, d) in anchor.items() if sc < ANCHOR_MIN_SCORE]
    if errors:
        raise RuntimeError(f'{rid}: NB3 {name} pass rejected: {"; ".join(errors)}. Nothing was published; re-roll it '
                           f'with --force-nb3 {rid}')
    return lock, leak, {t: round(sc, 3) for t, (sc, _) in anchor.items()}


def process_room(ctx, room):
    """Renders, NB3 passes and checks for one room; writes its JPEGs to the staging dir only.
    Returns (manifest entry, [(staged JPEG, live JPEG)])."""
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
    paths = {kind: guides / f'{rid}_{kind}_{ctx["guide_key"]}.{ext}' for kind, ext in
             (('sem', 'png'), ('depth', 'exr'), ('macro_nrm', 'exr'), ('sconce_mask', 'png'), ('guide', 'png'))}
    renders = dict(
        sem=lambda p: render_flat(scene, None, canvas, p, GUIDE['sem_samples'], exr=False),
        depth=lambda p: render_flat(scene, ctx['depth_mat'], canvas, p, GUIDE['sem_samples'], exr=True),
        macro_nrm=lambda p: render_flat(scene, ctx['macro_mat'], (W, H), p, MACRO_SAMPLES, exr=True),
        sconce_mask=lambda p: render_flat(scene, ctx['macro_mat'], (W, H), p, MACRO_SAMPLES, exr=False,
                                          holdout=lambda ob: ob.get('art_material') != SCONCE_MATERIAL))
    fresh = False
    for kind, fn in renders.items():
        if ctx['force_guides'] or not paths[kind].exists():
            fn(paths[kind])
            fresh = True
    guide_path = paths['guide']
    if fresh or not guide_path.exists():
        n_canvas, _, _ = camera_normals(read_rgba(paths['macro_nrm'], canvas), s, u, f)
        rgb = compose_semantic_guide(read_rgba(paths['sem']), read_rgba(paths['depth']), n_canvas,
                                     read_rgba(paths['sconce_mask'], canvas)[..., 3],
                                     torch_cues(ctx['priors'], room, vp, c['pos'], f, canvas))
        tmp = guide_path.with_name(guide_path.stem + '.part.png')
        write_image(tmp, rgb)
        os.replace(tmp, guide_path)
        log(f'{rid}: composed textureless guide {guide_path.name}')
    n_cam, geom, n_world = camera_normals(read_rgba(paths['macro_nrm']), s, u, f)
    check_macro(rid, n_cam, n_world, geom)
    sconces = read_rgba(paths['sconce_mask'])[..., 3][::-1] > 0.5
    anchors = sconce_anchors(ctx['priors'], room, vp, (W, H))
    if ctx['skip_nb3']:
        return None

    stats = {}

    def nb3_pass(name, prompt, src_path, ref, feature, truth=None, smooth_r=0, style_ref=None):
        path, key = ctx['nb3'].run(rid, name, prompt, src_path.read_bytes(), style_ref)
        out = to_plate(path, canvas, (W, H))[..., :3]
        stats[name] = validate_pass(rid, name, ref, out, geom, sconces, anchors, feature, truth, smooth_r)
        return path, key, out

    guide = to_plate(guide_path, canvas, (W, H))[..., :3]
    style, style_id = ctx['style_ref']() if rid != ctx['anchor'] else ctx['anchor_ref']
    lit_prompt = LIT_PROMPT.format(anchor=room_anchor(ctx['priors'], room)) + (STYLE_CHAIN_CLAUSE if style else '')
    lit_path, k_lit, lit = nb3_pass('lit', lit_prompt, guide_path, guide, iron_darkness, smooth_r=2, style_ref=style)
    if rid == ctx['anchor']:
        ctx['anchor_lit'] = (lit_path.read_bytes(), k_lit)
    base_path, k_base, base_raw = nb3_pass('base', BASE_PROMPT, lit_path, lit, iron_darkness)
    # the Cycles macro normals are the perfectly registered ground truth for the nrm score (flipped to top-first)
    macro_relief = {t: sc for t, (sc, _) in anchor_scores(sconces, relief(n_cam)[::-1], anchors).items()}
    _, k_nrm, nrm_rgb = nb3_pass('nrm', NB3.NORMALS_PROMPT_BASE + NRM_HINT, base_path, base_raw, normal_relief,
                                 macro_relief)

    keep = dilate(geom, 2)[..., None]
    L_lit, L_base, L_torch = split_torch(lit * keep, base_raw * keep)
    gain = round(float(max(L_torch.max(), 1e-4)), 6)
    staged = {k: ctx['stage'] / f'{rid}_{k}.jpg' for k in ('base', 'torch', 'nrm')}
    write_image(staged['base'], linear_to_srgb(L_base), JPEG_Q_COLOR)
    write_image(staged['torch'], linear_to_srgb(np.clip(L_torch / gain, 0.0, 1.0)), JPEG_Q_COLOR)

    rec = srgb_to_linear(read_rgba(staged['base'])[..., :3]) + gain * srgb_to_linear(read_rgba(staged['torch'])[..., :3])
    rmse = float(np.sqrt(np.mean((rec[geom] - L_lit[geom]) ** 2)))
    torch_mean = float(L_torch[geom].mean())
    log(f'{rid}: torchGain {gain}, torch mean {torch_mean:.4f}, reconstruction RMSE {rmse:.5f} (linear)')
    if rmse >= RECON_MAX_RMSE or torch_mean <= 0.002:
        raise RuntimeError(f'{rid}: HDR split check failed (RMSE {rmse:.5f}, torch mean {torch_mean:.5f})')

    nrm_out, nb3_cover = fuse_normals(n_cam, geom, nrm_rgb)
    write_image(staged['nrm'], nrm_out, JPEG_Q_NRM)
    log(f'{rid}: fused normals (NB3 detail on {nb3_cover:.1%} of geometry)')
    for k, p in staged.items():
        if image_info(p.read_bytes())[2:] != (W, H):
            raise RuntimeError(f'{rid}: staged {k} plate is not {W}x{H}')

    digest = {k: sha256(p.read_bytes()) for k, p in staged.items()}
    live = {k: ctx['jpeg_dir'] / f'{rid}_{k}_{digest[k][:16]}.jpg' for k in staged}
    r6 = lambda v: [round(float(x), 6) + 0.0 for x in v]   # + 0.0 folds −0.0
    rel = lambda p: Path(os.path.relpath(p, ctx['manifest_path'].parent)).as_posix()
    entry = dict(
        roomId=rid, width=W, height=H,
        base=rel(live['base']), torch=rel(live['torch']), nrm=rel(live['nrm']),
        sha256=digest,
        torchGain=gain,
        camera2d=dict(eye=r6(c['pos']), target=r6(c['target']), up=r6(WORLD_UP), fovDeg=float(c['fovDeg']),
                      aspect=W / H, near=NEAR, far=FAR, camRight=r6(s), camUp=r6(u), camBack=r6(-f),
                      viewProj=[round(float(x), 9) + 0.0 for x in vp.T.ravel()]),
        stats=dict(reconstructRmseLinear=round(rmse, 6), torchMeanLinear=round(torch_mean, 6),
                   torchMaxLinear=round(float(L_torch.max()), 6),
                   lockShiftPx={k: v[0] for k, v in stats.items()}, voidLeak={k: v[1] for k, v in stats.items()},
                   sconceAnchorScore={k: v[2] for k, v in stats.items()}),
        sources=dict(guide=ctx['guide_key'], lit=k_lit, base=k_base, nrm=k_nrm, **({'styleRef': style_id} if style else {})),
    )
    return entry, [(staged[k], live[k]) for k in staged]


def guide_cache_key(priors_sha, art_sha, static_sha, plate_wh, canvas_wh):
    """Fingerprint of everything the guide / macro / sconce-mask renders depend on (names their cache files)."""
    return sha256(json.dumps(dict(priors=priors_sha, art=art_sha, static=static_sha, plate=list(plate_wh),
                                  canvas=list(canvas_wh), guide=GUIDE, macroSamples=MACRO_SAMPLES,
                                  sconce=SCONCE_MATERIAL), sort_keys=True))[:16]


def plate_problems(entries, base):
    """Every JPEG the manifest entries name (relative to base, the manifest's directory) must be on disk with its
    recorded sha256; returns what is not."""
    problems = []
    for rid, e in entries.items():
        for k in ('base', 'torch', 'nrm'):
            p = base / e.get(k, '')
            if not e.get(k) or not p.is_file():
                problems.append(f'{rid} {k}: missing {e.get(k)}')
            elif sha256(p.read_bytes()) != e.get('sha256', {}).get(k):
                problems.append(f'{rid} {k}: {e[k]} does not match its recorded sha256')
    return problems


def previous_rooms(path, guide_key, keep):
    """Live manifest entries of the rooms a --rooms build keeps (ids in keep): only if each was built from this exact
    guide fingerprint (same priors, art manifest, static mesh/texture bytes, plate size and guide settings) and its
    JPEGs are still on disk with the recorded sha256. Checked before anything is rendered or paid for."""
    try:
        old = json.loads(path.read_text())
    except FileNotFoundError:
        raise SystemExit(f'--rooms needs an existing {path.name}; run a full build first') from None
    rooms = old.get('rooms', {})
    stale = sorted(rid for rid in keep if rooms.get(rid, {}).get('sources', {}).get('guide') != guide_key)
    if old.get('schemaVersion') != 1 or old.get('model') != NB3.MODEL or stale:
        raise SystemExit(f'{path.name} was built from other inputs (rooms {stale}); run a full build')
    problems = plate_problems({rid: rooms[rid] for rid in keep}, path.parent)
    if problems:
        raise SystemExit(f'{path.name} lists plates that are missing or stale ({"; ".join(problems)}); run a full build')
    return {rid: rooms[rid] for rid in keep}


def publish(files, manifest, path, out):
    """All rooms passed validation in staging. Copy each JPEG to its content-hashed live name (an existing file of
    that name already holds these bytes), verify every file the new manifest lists, switch the manifest in one
    atomic rename, then prune the plate JPEGs it no longer references. Until the rename the previous manifest and
    all of its files stay untouched, so an interruption never mixes plate generations."""
    for src, dst in files:
        if not (dst.is_file() and sha256(dst.read_bytes()) == sha256(src.read_bytes())):
            tmp = dst.with_name(dst.name + '.part')
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
    problems = plate_problems(manifest['rooms'], path.parent)
    if problems:
        raise RuntimeError(f'not publishing {path.name}: {"; ".join(problems)}')
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(manifest, indent=2) + '\n')
    os.replace(tmp, path)
    live = {(path.parent / e[k]).resolve() for e in manifest['rooms'].values() for k in ('base', 'torch', 'nrm')}
    owned = re.compile(rf'^({"|".join(map(re.escape, manifest["rooms"]))})_(base|torch|nrm)(_[0-9a-f]{{16}})?'
                       r'\.jpg(\.part)?$')
    pruned = [p for p in out.iterdir() if owned.match(p.name) and p.resolve() not in live]
    for p in pruned:
        p.unlink()
    return len(pruned)


def file_ref(path):
    """(image bytes, sources.styleRef) for a style reference given as a file."""
    data = Path(path).read_bytes()
    return data, f'file:{sha256(data)[:16]}'


@contextlib.contextmanager
def build_lock(path):
    """Exclusive fcntl.flock on path for the whole build (previous manifest → staging → publish → prune), so two
    publishing builds never interleave; a second build waits for the first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a') as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f'another plate build holds {path.name}; waiting for it')
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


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
    ap.add_argument('--force-nb3', nargs='?', const='all', default=None, metavar='ROOMS',
                    help='re-roll the NB3 passes of every built room, or only of these comma-separated room ids')
    ap.add_argument('--env-dir', default=None, help='directory holding the .env with GEMINI_API_KEY')
    ap.add_argument('--preview', action='store_true',
                    help='publish only the rooms built now to <out>/preview/plates_manifest.json (live manifest untouched)')
    ap.add_argument('--style-ref', default=None, metavar='IMAGE',
                    help="style reference for the non-anchor rooms' lit passes (default: the anchor room's lit output)")
    ap.add_argument('--anchor-ref', default=None, metavar='IMAGE',
                    help="approved still the anchor room's own lit pass matches (keeps a signed-off look when a geometry "
                         'edit forces the anchor to re-roll); the other rooms still chain from its new lit output')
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
    room_ids = [r['id'] for r in priors['rooms']]

    def room_list(arg, flag):
        ids = arg.split(',')
        if set(ids) - set(room_ids):
            raise SystemExit(f'{flag}: unknown room ids {sorted(set(ids) - set(room_ids))}')
        return ids
    rooms = [r for r in priors['rooms'] if not args.rooms or r['id'] in room_list(args.rooms, '--rooms')]
    force_nb3 = True if args.force_nb3 == 'all' else set(room_list(args.force_nb3, '--force-nb3') if args.force_nb3 else [])
    static_sha = static_inputs_sha(art, bundle)
    guide_key = guide_cache_key(priors_sha, art_sha, static_sha, (W, H), (Wc, Hc))
    manifest_path = (out / 'preview' if args.preview else bundle) / 'plates_manifest.json'
    keep = [] if args.preview else [rid for rid in room_ids if rid not in {r['id'] for r in rooms}]
    scene = bpy.context.scene
    cam, macro_mat, depth_mat = build_scene(art, bundle)
    ctx = dict(scene=scene, cam=cam, macro_mat=macro_mat, depth_mat=depth_mat, priors=priors, cache=cache,
               plate=(W, H), canvas=(Wc, Hc), guide_key=guide_key, skip_nb3=args.skip_nb3, force_guides=args.force_guides,
               nb3=NB3Cache(cache, force_nb3, args.env_dir, f'{W // g}:{H // g}'), anchor=room_ids[0],
               manifest_path=manifest_path, jpeg_dir=manifest_path.parent if args.preview else out,
               anchor_ref=file_ref(args.anchor_ref) if args.anchor_ref else (None, None))
    if args.skip_nb3:
        for r in rooms:
            process_room(ctx, r)
        log(f'guides ready in {cache / "guides"} (--skip-nb3: no API calls, no plates or manifest written)')
        return
    with build_lock(out / '.plates_build.lock'):
        previous = previous_rooms(manifest_path, guide_key, keep) if keep else {}

        def style_ref():
            """(image bytes, sources.styleRef) the non-anchor lit passes match: --style-ref, else the anchor room's lit
            output from this run, else the one its live manifest entry was built from (still in the NB3 cache)."""
            if args.style_ref:
                return file_ref(args.style_ref)
            if 'anchor_lit' in ctx:
                return ctx['anchor_lit']
            key = previous.get(ctx['anchor'], {}).get('sources', {}).get('lit')
            hits = sorted(cache.glob(f'{ctx["anchor"]}_lit_{key}.*')) if key else []
            hits = [p for p in hits if p.suffix in ('.png', '.jpg')]
            if not hits:
                raise SystemExit(f'no style reference: build {ctx["anchor"]} in the same run, keep it in the live '
                                 'manifest with its lit output cached, or pass --style-ref')
            return hits[0].read_bytes(), key
        ctx['style_ref'] = style_ref
        ctx['jpeg_dir'].mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='staging_', dir=cache))  # per run; published only after every check
        ctx['stage'] = stage
        try:
            built = {r['id']: process_room(ctx, r) for r in rooms}
            log(f'NB3 API calls this run: {ctx["nb3"].calls}')
            entries = {rid: built[rid][0] if rid in built else previous[rid] for rid in room_ids
                       if rid in built or rid in previous}
            manifest = dict(
                schemaVersion=1,
                sceneId=priors.get('id'),
                generator='tools/build_pop_nb3_plates.py',
                blender=bpy.app.version_string.split(' ')[0],
                model=NB3.MODEL,
                priors=priors_path.name,
                priorsSha256=priors_sha,
                artManifestSha256=art_sha,
                staticInputsSha256=static_sha,
                format=dict(
                    base='sRGB JPEG, upright top-row-first (v=0 top), torches-OFF energy-conserving base plate',
                    torch='sRGB JPEG, upright top-row-first, additive linear-HDR torch layer scaled by torchGain: '
                          'lin(lit) = lin(base) + flicker * torchGain * lin(torch)',
                    nrm='standard OpenGL camera-space normal JPEG, upright top-row-first: n_cam = normalize(rgb*2 - 1), '
                        '+X=camRight, +Y=camUp, +Z=camBack (Macro-Anchored RNM fused)',
                    projection='column-major 4x4 WebGPU viewProj (NDC z in [0, 1]); '
                               'plateUV = vec2(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5)',
                    transfer='iec-srgb',
                    guideMode=GUIDE['mode'],
                ),
                rooms=entries,
            )
            pruned = publish([f for rid in built for f in built[rid][1]], manifest, manifest_path, ctx['jpeg_dir'])
            if not args.preview:
                shutil.rmtree(out / 'preview', ignore_errors=True)
            log(f'published {3 * len(built)} plates ({", ".join(built)}) and {os.path.relpath(manifest_path, bundle)} '
                f'({len(entries)} rooms); '
                f'pruned {pruned} unreferenced plate JPEGs')
        finally:
            shutil.rmtree(stage, ignore_errors=True)


if __name__ == '__main__':
    try:
        main(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else [])
    except SystemExit:
        raise
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
