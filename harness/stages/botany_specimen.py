"""Botany specimen builder (Blender 5.2, run by harness/stages/botany_experiment_runner.py).

  blender/run -b --factory-startup -P harness/stages/botany_specimen.py -- <exp_dir> <job.json>

Builds one candidate into <exp_dir>/work/asset.blend and writes:
  work/specimen.json     species, parameters, organ counts, rods (rest geometry + mass/area/stiffness for Warp)
  runtime/botany_meta.json + runtime/botany_mesh.bin (BOT3) [+ runtime/botany_gsp2.bin]  for the WebGPU engine
Generators (job["generator"]):
  procedural   real geometry from species parameters (no alpha cards): lady_fern, broad_buckler, bracken,
               sitka_sapling, molinia_tuft, moss_cushion
  bundle_v2    the scene's current alpha-card fronds/sprays from bundle/botany_v2_mesh.bin (control: must fail the
               provenance gate, "no frond or spray takes its shape from a textured cutout")
  glb          import work/asset.glb or params.path (Valley CC0, Tripo/Marso/FAL output fetched by external_cmd)
job["params"]["representation"] = "mesh" | "gspl": gspl fits anisotropic Gaussians to the leaf triangles
(mu = area-weighted centroid, Sigma = area-weighted second moment, after the master plan's mesh->GSPL rule) and
renders them in Cycles as 2-sigma ellipsoid proxies (labelled as such; the runtime uses the true Gaussians).
Units: metres, Blender world Z up, plant base at the origin.
"""
import json, math, struct, sys, time
from pathlib import Path
import numpy as np
import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
EXP = Path(argv[0]).resolve()
JOB = json.loads(Path(argv[1]).read_text())
P = dict(JOB.get("params", {}))
ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / JOB.get("scene_dir", "scenes/03-forest-house")
WORK = EXP / "work"; RUNTIME = EXP / "runtime"
WORK.mkdir(parents=True, exist_ok=True); RUNTIME.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(int(P.get("seed", 7)))


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------------------------------------------------------
# Geometry accumulator: vertices, faces, per-vertex colour (linear albedo), branch id, arc position, organ material
# ---------------------------------------------------------------------------------------------------------------
class Geo:
    def __init__(self):
        self.v, self.f, self.col, self.bid, self.arc, self.mat = [], [], [], [], [], []

    def add(self, verts, faces, col, bid, arc, mat):
        base = len(self.v)
        self.v.extend(map(tuple, verts))
        self.f.extend(tuple(base + i for i in fc) for fc in faces)
        n = len(verts)
        col = np.broadcast_to(np.asarray(col, float), (n, 3))
        self.col.extend(map(tuple, col))
        self.bid.extend([bid] * n)
        self.arc.extend(np.broadcast_to(np.asarray(arc, float), (n,)).tolist())
        self.mat.extend([mat] * n)

    def tris(self):
        return sum(len(f) - 2 for f in self.f)


ORGANS = {}   # organ name -> Geo
def geo(name):
    return ORGANS.setdefault(name, Geo())


RODS = []     # one per branch: rest polyline, length, mass, area, stiffness, archetype
def rod(points, mass, area, k_base, archetype, damping):
    pts = np.asarray(points, float)
    L = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    RODS.append({"id": len(RODS), "points": pts.round(5).tolist(), "length_m": round(L, 4), "m_total_kg": mass,
                 "area_m2": area, "k_base": k_base, "archetype": archetype, "damping": damping})
    return len(RODS) - 1


def frame(t):
    """Orthonormal frame with tangent t."""
    t = t / np.linalg.norm(t)
    a = np.array([0, 0, 1.0]) if abs(t[2]) < 0.9 else np.array([1.0, 0, 0])
    b = np.cross(t, a); b /= np.linalg.norm(b)
    return t, b, np.cross(b, t)


def tube(g, pts, radii, col, bid, arcs, mat, sides=6):
    pts = np.asarray(pts, float); n = len(pts)
    verts, faces = [], []
    for i in range(n):
        t = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
        _, b, nn = frame(t)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(pts[i] + radii[i] * (math.cos(a) * b + math.sin(a) * nn))
    for i in range(n - 1):
        for k in range(sides):
            a0, a1 = i * sides + k, i * sides + (k + 1) % sides
            faces.append((a0, a1, a1 + sides, a0 + sides))
    g.add(verts, faces, col, bid, np.repeat(arcs, sides), mat)


def arched_curve(base, azim, elev0, arch, length, n, droop_exp=1.35):
    """Rachis/blade centreline: elevation falls from elev0 by arch * s^1.35 (same law as the Warp rod rest pose)."""
    pts = [np.asarray(base, float)]
    seg = length / (n - 1)
    for i in range(1, n):
        s = i / (n - 1)
        el = elev0 - arch * s ** droop_exp
        d = np.array([math.cos(el) * math.cos(azim), math.cos(el) * math.sin(azim), math.sin(el)])
        pts.append(pts[-1] + d * seg)
    return np.array(pts)


# ---------------------------------------------------------------------------------------------------------------
# Leaf blades with real outlines: serrated pinnules with a V-folded midrib
# ---------------------------------------------------------------------------------------------------------------
def blade(g, origin, axis, side, length, width, teeth, tooth_depth, fold, col, bid, arc, mat, k=None, curl=0.0, base_frac=0.15):
    """A flat-ish leaflet of given length/width along `axis`, lamina spanning `side`, outline with `teeth` serrations
    per side, midrib crease lifted by `fold` (rad). Returns faces as a midrib/edge strip (real 3D outline)."""
    axis = axis / np.linalg.norm(axis); side = side - axis * np.dot(side, axis); side /= np.linalg.norm(side)
    up = np.cross(axis, side)
    K = k or max(6, 2 * teeth + 4)
    vs = np.linspace(0, 1, K)
    w = width * np.sin(np.pi * np.clip(vs * (1 - base_frac) + base_frac, 0, 1)) ** 0.7
    if teeth > 0:
        saw = np.mod(vs * teeth, 1.0)
        w = w * (1 + tooth_depth * (saw ** 2 - 0.33))
    verts, faces = [], []
    for i, v in enumerate(vs):
        c = origin + axis * (v * length) + up * (curl * length * v * v)
        lift = up * (math.sin(fold) * w[i] * 0.5)
        verts += [c, c + side * w[i] * 0.5 - lift * 0.4, c - side * w[i] * 0.5 - lift * 0.4]
    for i in range(K - 1):
        m0, l0, r0 = 3 * i, 3 * i + 1, 3 * i + 2
        m1, l1, r1 = m0 + 3, l0 + 3, r0 + 3
        faces += [(m0, m1, l1, l0), (m0, r0, r1, m1)]
    g.add(verts, faces, col, bid, arc, mat)


def fern(species):
    d = {"lady_fern": dict(fronds=7, frond_len=0.75, pinnae=20, pinnules=12, teeth=4, tooth_depth=0.35, pinna_frac=0.2,
                           elev=1.15, arch=1.05, fold=0.35, stipe=0.18, col=(0.30, 0.42, 0.17), senescence=0.0),
         "broad_buckler": dict(fronds=6, frond_len=0.8, pinnae=16, pinnules=14, teeth=5, tooth_depth=0.45, pinna_frac=0.26,
                               elev=1.05, arch=0.95, fold=0.45, stipe=0.25, col=(0.20, 0.33, 0.12), senescence=0.0),
         "bracken": dict(fronds=4, frond_len=0.95, pinnae=10, pinnules=16, teeth=0, tooth_depth=0.0, pinna_frac=0.38,
                         elev=1.35, arch=0.75, fold=0.5, stipe=0.42, col=(0.47, 0.25, 0.10), senescence=0.85)}[species]
    d.update({k: P[k] for k in d if k in P})
    col0 = srgb_to_lin(d["col"])
    F = int(d["fronds"])
    for fi in range(F):
        azim = 2 * math.pi * fi / F + rng.uniform(-0.3, 0.3)
        L = d["frond_len"] * rng.uniform(0.8, 1.15)
        elev = d["elev"] + rng.uniform(-0.15, 0.15)
        arch = d["arch"] * rng.uniform(0.85, 1.2)
        base = np.array([0.03 * math.cos(azim), 0.03 * math.sin(azim), 0.0])
        n_r = 28
        rach = arched_curve(base, azim, elev, arch, L, n_r)
        bid = rod(rach[np.linspace(0, n_r - 1, 12).astype(int)], mass=0.022 * L / 0.72, area=0.095 * (L / 0.72) ** 2, k_base=4.2 * (0.72 / L) ** -1,
                  archetype="lady_fern_frond" if species != "bracken" else "bracken_frond", damping=1.35)
        arcs = np.linspace(0, 1, n_r)
        stem_col = srgb_to_lin((0.22, 0.20, 0.10)) if d["senescence"] < 0.5 else srgb_to_lin((0.30, 0.17, 0.08))
        tube(geo("stem"), rach, 0.0035 * (1 - 0.8 * arcs) + 0.0006, stem_col, bid, arcs, 3)
        # pinnae, alternate
        Pn = int(d["pinnae"])
        for pi in range(2 * Pn):
            sgn = 1 if pi % 2 == 0 else -1
            s = d["stipe"] + (1 - d["stipe"] - 0.03) * (pi // 2 + 0.5 * (pi % 2)) / Pn
            idx = min(int(s * (n_r - 1)), n_r - 2)
            p0 = rach[idx] + (rach[idx + 1] - rach[idx]) * (s * (n_r - 1) - idx)
            tng = rach[idx + 1] - rach[idx]; tng /= np.linalg.norm(tng)
            lat = np.cross(tng, np.array([0, 0, 1.0])); lat /= max(np.linalg.norm(lat), 1e-6)
            u = (s - d["stipe"]) / (1 - d["stipe"])
            plen = d["pinna_frac"] * L * (math.sin(math.pi * min(0.08 + 0.92 * u ** 0.75, 1.0)) ** 0.85)
            if species == "bracken":
                plen = d["pinna_frac"] * L * (1 - u) ** 0.8
            pax = lat * sgn * math.cos(0.55) + tng * math.sin(0.55)
            pax = pax - np.array([0, 0, 0.18 * u]); pax /= np.linalg.norm(pax)
            jit = rng.uniform(0.9, 1.1)
            col = col0 * jit * (1 + 0.25 * d["senescence"] * rng.uniform(-1, 1)) * np.array([1 + 0.15 * u * d["senescence"], 1, 1])
            Q = max(int(d["pinnules"] * (0.4 + 0.6 * math.sin(math.pi * min(0.1 + 0.9 * u, 1)))), 0)
            if Q < 2 or plen < 0.03:
                blade(geo("leaf"), p0, pax, np.cross(np.array([0, 0, 1.0]), pax), max(plen, 0.012), max(plen, 0.012) * 0.3,
                      int(d["teeth"]), d["tooth_depth"], d["fold"], col, bid, s, 0 if species != "bracken" else 1)
                continue
            costa = np.array([p0 + pax * plen * t for t in np.linspace(0, 1, 6)])
            tube(geo("stem"), costa, np.full(6, 0.0009), stem_col, bid, np.full(6, s), 3, sides=4)
            for qj in range(2 * Q):
                qs = 1 if qj % 2 == 0 else -1
                v = (qj // 2 + 0.3 + 0.4 * (qj % 2)) / Q
                q0 = p0 + pax * plen * v
                # pinnules touch their neighbours along the costa, as in Athyrium/Dryopteris
                qwid = 1.15 * plen / Q * (1 - 0.35 * v)
                qlen = max(plen * 0.16 * (1 - 0.6 * v), qwid * 2.2) * rng.uniform(0.92, 1.08)
                qside = np.cross(pax, np.array([0, 0, 1.0])); qside /= max(np.linalg.norm(qside), 1e-6)
                qax = pax * 0.45 + qside * qs * 0.89
                blade(geo("leaf"), q0, qax, pax, qlen, qwid, int(d["teeth"]), d["tooth_depth"], d["fold"],
                      col * rng.uniform(0.94, 1.06), bid, s, 0 if species != "bracken" else 1, curl=-0.15)


def sitka_sapling():
    H = float(P.get("height", 1.3)); W = int(P.get("whorls", 6)); per = int(P.get("branches_per_whorl", 5))
    dens = float(P.get("needle_density", 320)); nl = float(P.get("needle_len", 0.019))
    top, under = srgb_to_lin(P.get("needle_col", (0.16, 0.24, 0.17))), srgb_to_lin(P.get("needle_under", (0.38, 0.45, 0.42)))
    bark = srgb_to_lin((0.25, 0.19, 0.14))
    trunk = np.array([[0.01 * math.sin(3 * t), 0.0, H * t] for t in np.linspace(0, 1, 16)])
    tb = rod(trunk[::2][:8], mass=0.6, area=0.25, k_base=60.0, archetype="sitka_sapling_bough", damping=1.15)
    tube(geo("wood"), trunk, 0.022 * (1 - np.linspace(0, 1, 16)) + 0.003, bark, tb, np.linspace(0, 1, 16), 3, sides=8)

    def needles(pts, bid, arcs):
        g = geo("needles")
        seg = np.diff(pts, axis=0); lens = np.linalg.norm(seg, axis=1)
        for i, sl in enumerate(lens):
            n = int(dens * sl + rng.uniform())
            t, b, nn = frame(seg[i])
            for _ in range(n):
                a = rng.uniform(0, 2 * math.pi); f = rng.uniform()
                base = pts[i] + seg[i] * f
                d = t * 0.55 + (math.cos(a) * b + math.sin(a) * nn) * 0.83
                d /= np.linalg.norm(d)
                L = nl * rng.uniform(0.8, 1.15)
                _, nb, nn2 = frame(d)
                # rhombic needle: 4 ridge vertices at mid-length, sharp tip
                w, h = 0.0006, 0.0004
                mid = base + d * L * 0.45
                vs = [base, mid + nb * w, mid + nn2 * h, mid - nb * w, mid - nn2 * h, base + d * L]
                fc = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1), (5, 2, 1), (5, 3, 2), (5, 4, 3), (5, 1, 4)]
                # upper faces green, lower faces glaucous (stomatal bands)
                cols = [top, top, top, under, under, top]
                g.add(vs, fc, cols, bid, arcs[i], 2)

    for wi in range(W):
        z = H * (0.18 + 0.75 * wi / max(W - 1, 1))
        blen = 0.55 * (1 - wi / W) ** 0.8 + 0.08
        for bi in range(per):
            az = 2 * math.pi * (bi + 0.37 * wi) / per + rng.uniform(-0.2, 0.2)
            base = np.array([0, 0, z])
            br = arched_curve(base, az, 0.18, 0.35, blen, 10)
            bid = rod(br, mass=0.14 * blen / 0.85, area=0.14 * blen / 0.85, k_base=28.0, archetype="sitka_sapling_bough", damping=1.15)
            arcs = np.linspace(0, 1, 10)
            tube(geo("wood"), br, 0.006 * (1 - arcs) + 0.0012, bark, bid, arcs, 3, sides=5)
            needles(br, bid, arcs)
            for li in range(3):
                s = 0.3 + 0.22 * li; k = int(s * 9)
                lat = arched_curve(br[k], az + (0.7 if li % 2 else -0.7), 0.1, 0.25, blen * 0.35, 5)
                tube(geo("wood"), lat, np.full(5, 0.0011), bark, bid, np.full(5, s), 3, sides=4)
                needles(lat, bid, np.full(5, s))
    needles(trunk[10:], tb, np.linspace(0.6, 1, 6))


def molinia_tuft():
    B = int(P.get("blades", 140)); L0 = float(P.get("blade_len", 0.5)); straw = float(P.get("straw", 0.8))
    green, buff = srgb_to_lin((0.33, 0.40, 0.17)), srgb_to_lin((0.62, 0.46, 0.27))
    for i in range(B):
        az = rng.uniform(0, 2 * math.pi); L = L0 * rng.uniform(0.6, 1.2)
        base = np.array([0.04 * math.cos(az) * rng.uniform(), 0.04 * math.sin(az) * rng.uniform(), 0])
        c = arched_curve(base, az, rng.uniform(1.0, 1.4), rng.uniform(0.9, 1.6), L, 12)
        bid = rod(c, mass=0.0045 * L / 0.48, area=0.014 * L / 0.48, k_base=1.45, archetype="molinia_tussock_blade", damping=1.85)
        col = buff * rng.uniform(0.85, 1.1) if rng.uniform() < straw else green
        width = 0.006 * rng.uniform(0.7, 1.2); twist = rng.uniform(-2.5, 2.5)
        verts, faces = [], []
        for k, p in enumerate(c):
            s = k / 11
            t = c[min(k + 1, 11)] - c[max(k - 1, 0)]
            _, b, nn = frame(t)
            a = twist * s
            side = math.cos(a) * b + math.sin(a) * nn
            fold = math.sin(a) * b * -1 + math.cos(a) * nn
            w = width * (1 - s ** 1.6) + 0.0004
            verts += [p, p + side * w * 0.5 - fold * w * 0.15, p - side * w * 0.5 - fold * w * 0.15]
        for k in range(11):
            m0 = 3 * k
            faces += [(m0, m0 + 3, m0 + 4, m0 + 1), (m0, m0 + 2, m0 + 5, m0 + 3)]
        geo("blades").add(verts, faces, col, bid, np.repeat(np.linspace(0, 1, 12), 3), 7)


def moss_cushion():
    S = int(P.get("shoots", 2600)); R = float(P.get("radius", 0.16)); Hh = float(P.get("dome", 0.06))
    col = srgb_to_lin(P.get("col", (0.28, 0.36, 0.10)))
    bid = rod(np.array([[0, 0, 0], [0, 0, Hh]]), mass=0.05, area=0.05, k_base=50.0, archetype="moss_cushion", damping=2.0)
    for _ in range(S):
        r = R * math.sqrt(rng.uniform()); a = rng.uniform(0, 2 * math.pi)
        x, y = r * math.cos(a), r * math.sin(a)
        z = Hh * max(1 - (r / R) ** 2, 0) ** 0.5
        n = np.array([x / R * 0.6, y / R * 0.6, 1.0]); n /= np.linalg.norm(n)
        h = rng.uniform(0.008, 0.016)
        base = np.array([x, y, z - 0.004])
        stem = [base + n * h * t for t in np.linspace(0, 1, 4)]
        tube(geo("moss"), stem, np.full(4, 0.0004), col * 0.7, bid, np.full(4, r / R), 4, sides=3)
        for li in range(5):
            t = 0.25 + 0.15 * li; a2 = rng.uniform(0, 2 * math.pi)
            p = base + n * h * t
            _, b, nn = frame(n)
            out = (math.cos(a2) * b + math.sin(a2) * nn) * 0.8 + n * 0.6
            blade(geo("moss"), p, out, np.cross(out, n) + 1e-4, 0.003, 0.0012, 0, 0, 0.3, col * rng.uniform(0.85, 1.15), bid, r / R, 4, k=4)


# ---------------------------------------------------------------------------------------------------------------
# Controls and imports
# ---------------------------------------------------------------------------------------------------------------
def bundle_v2():
    """The current scene bundle's curved alpha cards (control). Branch subset by archetype; camera space -> Z-up."""
    meta = json.loads((SCENE / "bundle/botany_meta.json").read_text())
    d = (SCENE / "bundle" / meta["mesh_file"]).read_bytes()
    nv, nt = struct.unpack("<II", d[4:12])
    v = np.frombuffer(d, np.float32, nv * 12, 12).reshape(nv, 12)
    tri = np.frombuffer(d, np.uint32, nt * 3, 12 + nv * 48).reshape(nt, 3)
    arch = int(P.get("archetype", 0)); maxb = int(P.get("max_branches", 9))
    br = [b for b in meta["branches"] if b["archetype"] == arch]
    anchors = {}
    for b in br: anchors.setdefault(tuple(b["anchor_cam"]), []).append(b["id"])
    first = sorted(anchors.items(), key=lambda kv: -len(kv[1]))[0]
    keep = set(first[1][:maxb])
    spec = json.loads((SCENE / "proxy/site/site_spec.json").read_text())
    R_c2w = np.array(spec["camera"]["R_c2w"])
    anchor = np.array(first[0])
    tmask = np.isin(v[tri[:, 0], 8].astype(int), list(keep))
    used = np.unique(tri[tmask])
    remap = -np.ones(nv, int); remap[used] = np.arange(len(used))
    pw = (R_c2w @ (v[used, :3] - anchor).T).T
    me = bpy.data.meshes.new("cards")
    me.from_pydata(pw.tolist(), [], remap[tri[tmask]].tolist())
    uvl = me.uv_layers.new(name="UVMap")
    uv = v[used, 6:8].copy(); uv[:, 1] = 1 - uv[:, 1]
    loops = np.array([l.vertex_index for l in me.loops])
    uvl.data.foreach_set("uv", uv[loops].ravel())
    ob = bpy.data.objects.new("cards", me); bpy.context.scene.collection.objects.link(ob)
    mat_tex = "sitka_twig_specimen" if arch != 0 else "lady_fern_frond_specimen"
    img = SCENE / f"assets/materials_v2/{mat_tex}/{mat_tex}_rgba.png"
    ob.data.materials.append(card_material(img))
    for b in br:
        if b["id"] in keep:
            a = R_c2w @ (np.array(b["anchor_cam"]) - anchor); dd = R_c2w @ np.array(b["dir_cam"])
            rod(np.array([a + dd * b["length_m"] * t for t in np.linspace(0, 1, 12)]), 0.022, 0.095, 4.2,
                "lady_fern_frond" if arch == 0 else "sitka_sapling_bough", 1.35)
    return [ob]


def import_glb():
    path = Path(P.get("path") or (WORK / "asset.glb"))
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    obs = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    sc = float(P.get("scale", 1.0))
    for o in obs:
        o.scale = [s * sc for s in o.scale]
        for m in o.data.materials:
            if m: m["botany_class"] = P.get("class", "leaf")
    bpy.context.view_layer.update()
    pts = []
    for o in obs:
        n = len(o.data.vertices); co = np.empty(n * 3, np.float32); o.data.vertices.foreach_get("co", co)
        M = np.array(o.matrix_world); pts.append(co.reshape(-1, 3)[:: max(1, n // 400)] @ M[:3, :3].T + M[:3, 3])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if len(pts):
        lo, hi = pts.min(0), pts.max(0)
        for o in obs: o.location.x -= (lo[0] + hi[0]) / 2; o.location.y -= (lo[1] + hi[1]) / 2; o.location.z -= lo[2]
        rod(np.array([[0, 0, 0], [0, 0, hi[2] - lo[2]]]), 0.05, 0.05, 10.0, P.get("archetype", "lady_fern_frond"), 1.3)
    return obs


# ---------------------------------------------------------------------------------------------------------------
# Materials (Cycles). Leaf: Principled (cuticle) mixed with Translucent (thin lamina transmission), optional water
# film as Principled coat at IOR 1.333. Custom properties carry the class and transmittance for the judge/runtime.
# ---------------------------------------------------------------------------------------------------------------
def principled_material(name, cls, rough, transl, trans_rgb, wet, coat_rough=0.05):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_name = "albedo"; attr.attribute_type = "GEOMETRY"
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["IOR"].default_value = 1.45
    if wet > 0:
        bsdf.inputs["Coat Weight"].default_value = wet
        bsdf.inputs["Coat Roughness"].default_value = coat_rough
        bsdf.inputs["Coat IOR"].default_value = 1.333
    shader = bsdf.outputs[0]
    if transl > 0:
        # thin-lamina diffuse transmission: the mix weight times this colour is the leaf's transmittance T(rgb)
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        tr.inputs["Color"].default_value = (*[min(1.0, c / transl) for c in trans_rgb], 1)
        mix = nt.nodes.new("ShaderNodeMixShader"); mix.inputs[0].default_value = transl
        nt.links.new(bsdf.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
        shader = mix.outputs[0]
    nt.links.new(shader, out.inputs["Surface"])
    m["botany_class"] = cls; m["botany_trans"] = list(trans_rgb); m["botany_rough"] = rough
    return m


def card_material(img_path):
    m = bpy.data.materials.new("card_leaf"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = bpy.data.images.load(str(img_path))
    tex.image.alpha_mode = "STRAIGHT"
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"]); nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.5
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    m["botany_class"] = "leaf"; m["botany_trans"] = [0.1, 0.24, 0.035]; m["botany_cutout_image"] = str(img_path)
    return m


def build_objects():
    wet = float(P.get("wet", 0.6))
    mats = {
        "leaf": principled_material("leaf", "leaf", P.get("leaf_rough", 0.45), P.get("translucency", 0.3), (0.10, 0.24, 0.035), wet),
        "stem": principled_material("stem", "stem", 0.6, 0.0, (0, 0, 0), wet * 0.5),
        "wood": principled_material("wood", "wood", 0.8, 0.0, (0, 0, 0), wet * 0.3, 0.12),
        "needles": principled_material("needles", "leaf", P.get("leaf_rough", 0.38), P.get("translucency", 0.15), (0.06, 0.14, 0.025), wet),
        "blades": principled_material("blades", "leaf", P.get("leaf_rough", 0.5), P.get("translucency", 0.25), (0.12, 0.16, 0.06), wet),
        "moss": principled_material("moss", "moss", 0.85, 0.1, (0.05, 0.12, 0.03), wet * 0.25),
    }
    obs = []
    for organ, g in ORGANS.items():
        if not g.v: continue
        me = bpy.data.meshes.new(organ)
        me.from_pydata(g.v, [], g.f)
        me.update()
        col = np.asarray(g.col, np.float32)
        a = me.attributes.new("albedo", "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.c_[col, np.ones(len(col))].ravel())
        for nm, arr in (("branch_id", g.bid), ("arc_t", g.arc), ("rt_mat", g.mat)):
            at = me.attributes.new(nm, "FLOAT", "POINT"); at.data.foreach_set("value", np.asarray(arr, np.float32))
        for p in me.polygons: p.use_smooth = True
        ob = bpy.data.objects.new(organ, me); bpy.context.scene.collection.objects.link(ob)
        ob.data.materials.append(mats[organ]); obs.append(ob)
    return obs


# ---------------------------------------------------------------------------------------------------------------
# GSPL fit and runtime export
# ---------------------------------------------------------------------------------------------------------------
def tri_arrays(objs):
    V, T, C, B, A, M = [], [], [], [], [], []
    off = 0
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        oe = o.evaluated_get(dg); me = oe.to_mesh()
        me.calc_loop_triangles()
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
        tri = np.empty(len(me.loop_triangles) * 3, np.int64); me.loop_triangles.foreach_get("vertices", tri)
        def attr(nm, k=1, dflt=0.0):
            if nm in me.attributes:
                a = np.empty(n * k, np.float32); me.attributes[nm].data.foreach_get("color" if k == 4 else "value", a); return a.reshape(n, k) if k > 1 else a
            return np.full((n, k) if k > 1 else n, dflt, np.float32)
        V.append(co); T.append(tri.reshape(-1, 3) + off); C.append(attr("albedo", 4, 0.2)[:, :3] if "albedo" in me.attributes else np.full((n, 3), 0.15, np.float32))
        B.append(attr("branch_id", dflt=0)); A.append(attr("arc_t", dflt=0.5)); M.append(attr("rt_mat", dflt=0))
        off += n; oe.to_mesh_clear()
    if not V:   # every organ became splats: an empty mesh is valid
        return (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int64), np.zeros((0, 3), np.float32),
                np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    return np.concatenate(V), np.concatenate(T), np.concatenate(C), np.concatenate(B), np.concatenate(A), np.concatenate(M)


def fit_gspl(V, T, C, B, A, M, merge):
    """Area-weighted Gaussians over runs of `merge` consecutive (adjacent-by-construction) triangles."""
    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1) + 1e-12
    cen = (p0 + p1 + p2) / 3
    cov_t = sum(np.einsum("ni,nj->nij", p - cen, p - cen) for p in (p0, p1, p2)) / 12.0
    nrm = np.cross(p1 - p0, p2 - p0); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    n = len(T) // merge
    out = []
    for g in range(n):
        sl = slice(g * merge, (g + 1) * merge)
        w = area[sl] / area[sl].sum()
        mu = (w[:, None] * cen[sl]).sum(0)
        d = cen[sl] - mu
        S = (w[:, None, None] * (cov_t[sl] + np.einsum("ni,nj->nij", d, d))).sum(0) + np.eye(3) * 1e-8
        nn = (w[:, None] * nrm[sl]).sum(0); nn /= np.linalg.norm(nn) + 1e-9
        S += np.outer(nn, nn) * (0.0003 ** 2)          # lamina thickness
        ev, evec = np.linalg.eigh(S)
        if np.linalg.det(evec) < 0: evec[:, 0] *= -1
        sc = np.sqrt(np.maximum(ev, 1e-10))
        q = mat_to_quat(evec)
        c = (w[:, None] * C[T[sl, 0]]).sum(0)
        out.append([*mu, 0.9, *sc, 0.7, *q, *c, 0.8, *nn, 0.45, float(B[T[g * merge, 0]]), float(A[T[g * merge, 0]]), 3.0, 0.3])
    return np.asarray(out, np.float32)


def mat_to_quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1) * 2; return [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]])); j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0, 0, 0, 0]; q[i] = 0.25 * s; q[j] = (R[j, i] + R[i, j]) / s; q[k] = (R[k, i] + R[i, k]) / s; q[3] = (R[k, j] - R[j, k]) / s
    return q


def splat_proxies(G, src_mat=None):
    """2-sigma ellipsoids for Cycles (one mesh, 8x4 UV sphere per splat)."""
    nu, nv = 8, 4
    sv = []
    for i in range(1, nv):
        th = math.pi * i / nv
        for j in range(nu):
            ph = 2 * math.pi * j / nu
            sv.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
    sv = np.array([(0, 0, 1)] + sv + [(0, 0, -1)])
    sf = [(0, 1 + j, 1 + (j + 1) % nu) for j in range(nu)]
    for i in range(nv - 2):
        for j in range(nu):
            a = 1 + i * nu + j; b = 1 + i * nu + (j + 1) % nu
            sf.append((a, a + nu, b + nu, b))
    last = len(sv) - 1
    sf += [(last, 1 + (nv - 2) * nu + (j + 1) % nu, 1 + (nv - 2) * nu + j) for j in range(nu)]
    verts, faces, cols = [], [], []
    for k, s in enumerate(G):
        q = s[8:12]; x, y, z, w = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        pts = (R @ (sv * 2 * np.maximum(s[4:7], 0.0004)).T).T + s[0:3]
        base = len(verts); verts.extend(pts.tolist()); faces.extend([tuple(base + i for i in f) for f in sf]); cols.extend([s[12:15]] * len(sv))
    me = bpy.data.meshes.new("gspl_proxy"); me.from_pydata(verts, [], faces)
    a = me.attributes.new("albedo", "FLOAT_COLOR", "POINT"); c = np.asarray(cols, np.float32)
    a.data.foreach_set("color", np.c_[c, np.ones(len(c))].ravel())
    ob = bpy.data.objects.new("gspl_proxy", me); bpy.context.scene.collection.objects.link(ob)
    # same optics as the organs the splats replace (the sweep's leaf_rough / translucency / species tint)
    tr = tuple(src_mat.get("botany_trans", (0.10, 0.24, 0.035))) if src_mat is not None else (0.10, 0.24, 0.035)
    rough = float(src_mat.get("botany_rough", P.get("leaf_rough", 0.45))) if src_mat is not None else float(P.get("leaf_rough", 0.45))
    m = principled_material("gspl_leaf", "leaf", rough, float(P.get("translucency", 0.3)), tr, float(P.get("wet", 0.6)))
    m["botany_proxy"] = "ellipsoid_2sigma"
    ob.data.materials.append(m)
    return ob


def export_runtime(objs, G):
    if JOB.get("generator") == "bundle_v2":
        meta0 = json.loads((SCENE / "bundle/botany_meta.json").read_text())
        meta0["texture_base"] = "../../../bundle/"; meta0["mesh_file"] = "../../../bundle/" + meta0["mesh_file"]
        (RUNTIME / "botany_meta.json").write_text(json.dumps(meta0, indent=1))
        return int(meta0["n_tris"])
    """BOT3 (BOT2 + packed RGBA8 albedo per vertex) placed at the scene's fern anchor in camera space."""
    V, T, C, B, A, M = tri_arrays(objs)
    spec = json.loads((SCENE / "proxy/site/site_spec.json").read_text())
    R_w2c = np.array(spec["camera"]["R_c2w"]).T
    meta0 = json.loads((SCENE / "bundle/botany_meta.json").read_text())
    anchor = np.array(P.get("anchor_cam", meta0["branches"][0]["anchor_cam"]))
    Vc = (R_w2c @ V.T).T + anchor
    # smooth vertex normals
    N = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for k in range(3): np.add.at(N, T[:, k], fn)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    Nc = (R_w2c @ N.T).T
    srgb = np.where(C <= 0.0031308, C * 12.92, 1.055 * np.power(np.clip(C, 0, 1), 1 / 2.4) - 0.055)
    rgba = (np.clip(srgb, 0, 1) * 255).round().astype(np.uint32)
    packed = (rgba[:, 0] | (rgba[:, 1] << 8) | (rgba[:, 2] << 16) | (255 << 24)).view(np.float32)
    vb = np.c_[Vc, Nc, np.zeros((len(V), 2)), B, A, np.zeros(len(V)), M].astype(np.float32)
    vb = np.c_[vb, packed[:, None]].astype(np.float32)
    with open(RUNTIME / "botany_mesh.bin", "wb") as f:
        f.write(struct.pack("<4sII", b"BOT3", len(vb), len(T))); f.write(vb.tobytes()); f.write(T.astype(np.uint32).tobytes())
    branches = []
    for r in RODS:
        pts = np.asarray(r["points"]); a = R_w2c @ pts[0] + anchor; d = R_w2c @ (pts[-1] - pts[0])
        branches.append({"id": r["id"], "archetype": ARCH_IDS.get(r["archetype"], 0), "anchor_cam": a.round(4).tolist(),
                         "dir_cam": (d / (np.linalg.norm(d) + 1e-9)).round(4).tolist(), "length_m": r["length_m"], "phase": 0.0})
    meta = {"version": 3, "mesh_file": "botany_mesh.bin", "modes_file": "botany_modes.json",
            "textures": meta0["textures"], "texture_base": "../../../bundle/", "n_verts": int(len(vb)), "n_tris": int(len(T)),
            "branches": branches, "archetype_names": list(ARCH_IDS)}
    if G is not None and len(G):
        Gc = G.copy()
        Gc[:, 0:3] = (R_w2c @ G[:, 0:3].T).T + anchor
        Gc[:, 16:19] = (R_w2c @ G[:, 16:19].T).T
        # camera space is mirrored relative to Blender's world (det R = -1), so a quaternion cannot carry the frame:
        # transform Sigma = R S^2 R^T and diagonalise again
        for k in range(len(Gc)):
            q = G[k, 8:12]; x, y, z, w = q
            Rk = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            Sg = R_w2c @ (Rk @ np.diag(G[k, 4:7] ** 2) @ Rk.T) @ R_w2c.T
            ev, evec = np.linalg.eigh(Sg)
            if np.linalg.det(evec) < 0: evec[:, 0] *= -1
            Gc[k, 4:7] = np.sqrt(np.maximum(ev, 1e-12)); Gc[k, 8:12] = mat_to_quat(evec)
        with open(RUNTIME / "botany_gsp2.bin", "wb") as f:
            f.write(b"GSP2" + struct.pack("<I", len(Gc))); f.write(Gc.astype(np.float32).tobytes())
        meta["splat_file"] = "botany_gsp2.bin"
    (RUNTIME / "botany_meta.json").write_text(json.dumps(meta, indent=1))
    return int(len(T))


def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw * bx + bw * ax + ay * bz - az * by, aw * by + bw * ay + az * bx - ax * bz, aw * bz + bw * az + ax * by - ay * bx, aw * bw - ax * bx - ay * by - az * bz]


ARCH_IDS = {"lady_fern_frond": 0, "sitka_sapling_bough": 1, "sitka_overhang_bough": 2, "molinia_tussock_blade": 3,
            "bracken_frond": 0, "moss_cushion": 3}


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gen = JOB.get("generator", "procedural")
    species = P.get("species", JOB.get("family"))
    if gen == "procedural":
        if species in ("lady_fern", "broad_buckler", "bracken"): fern(species)
        elif species == "sitka_sapling": sitka_sapling()
        elif species == "molinia_tuft": molinia_tuft()
        elif species == "moss_cushion": moss_cushion()
        else: raise SystemExit(f"unknown species {species!r}")
        objs = build_objects()
    elif gen == "bundle_v2":
        objs = bundle_v2()
    elif gen in ("glb", "external_cmd"):
        objs = import_glb()
    else:
        raise SystemExit(f"unknown generator {gen!r}")
    G = None
    rep = P.get("representation", "mesh")
    if rep in ("gspl", "hybrid"):
        # hybrid: leaves and moss become splats, stems and wood stay mesh; gspl: every organ becomes splats
        leafy = [o for o in objs if rep == "gspl" or any(m and m.get("botany_class") in ("leaf", "moss") for m in o.data.materials)]
        V, T, C, B, A, M = tri_arrays(leafy)
        G = fit_gspl(V, T, C, B, A, M, int(P.get("splat_merge", 4)))
        src = next((m for o in leafy for m in o.data.materials if m and m.get("botany_class") in ("leaf", "moss")), None)
        src = {k: (list(src[k]) if k == "botany_trans" else src[k]) for k in ("botany_trans", "botany_rough") if src is not None and k in src}
        keep = [o for o in objs if o not in leafy]
        for o in leafy: bpy.data.objects.remove(o, do_unlink=True)
        objs = keep + [splat_proxies(G, src)]
    rt_objs = [o for o in objs if not (o.data.materials and o.data.materials[0] and o.data.materials[0].get("botany_proxy"))]
    n_rt_tris = export_runtime(rt_objs, G)
    tris = sum(len(o.data.polygons) for o in objs)
    tri_true = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in objs)
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK / "asset.blend"))
    out = {"generator": gen, "species": species, "params": P, "objects": [o.name for o in objs], "faces": tris,
           "triangles": tri_true, "runtime_triangles": n_rt_tris, "splats": 0 if G is None else int(len(G)),
           "organs": {k: {"verts": len(g.v), "tris": g.tris()} for k, g in ORGANS.items()},
           "rods": RODS, "build_s": round(time.time() - t0, 2), "blender": bpy.app.version_string}
    (WORK / "specimen.json").write_text(json.dumps(out))
    print("RESULT", json.dumps({k: out[k] for k in ("generator", "species", "triangles", "splats", "build_s")}))


main()
