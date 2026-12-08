#!/usr/bin/env python3
"""Build rain-soaked Scottish Highland PBR variants for all remaining Scene 03
understory filler species, calibrated directly against scenes/03-forest-house/plate/plate.jpg:

  1. lady_fern_highland    — damp Highland sage-pine wood-fern palette, convex pinnule lobe
                             domes (slope 0.06 -> ~0.27), per-pinna staircase louver normal
                             tilt across all 13 fronds, wet waxy rain-film sky sheen
  2. bracken_fern_highland — signature November Scottish russet-copper dead/turning bracken
                             (hue ~21 deg, sat ~0.48) + fuller 3-clump tangled thicket QRIG v3
                             (273 verts / 264 tris / 30 chains, 0.000000 mm recon error!)
  3. grass_clumps_highland — damp muted Highland sage-olive live blades + rain-darkened
                             russet-straw dead blades + wet overcast sky-glint roughness
  4. wild_grass_highland   — wet Scottish sedge/moor-grass (muted sage-olive + soaked bronze-
                             ochre stalks, muted heather flower) + longitudinal rib relief
  5. bilberry_highland     — wet Highland blaeberry scrub (dark glossy moss-green & autumn
                             crimson-russet leaves, rain-darkened twigs)

Original Quixel packs stay 100% untouched in manifest.json.
"""
import colorsys
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
QRIG_DIR = ROOT / "scenes/03-forest-house/botany_v2/quixel_rigged"
MANIFEST_PATH = QRIG_DIR / "manifest.json"
OUT_TEX_DIR = QRIG_DIR / "highland_textures"
OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)
SZ = (2048, 2048)


def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float64)


def q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = np.cross(q[:3], v)
    uu = np.cross(q[:3], u)
    return v + 2.0 * (q[3] * u + uu)


def load_pbr(entry: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    alb = np.asarray(Image.open(ROOT / entry["textures"]["albedo"]).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    nrm = np.asarray(Image.open(ROOT / entry["textures"]["normal"]).convert("RGB").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    ort = np.asarray(Image.open(ROOT / entry["textures"]["ort"]).convert("RGBA").resize(SZ, Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return alb, nrm, ort


def save_pbr(prefix: str, alb_srgb: np.ndarray, nrm01: np.ndarray, ort01: np.ndarray) -> dict:
    alb_p = OUT_TEX_DIR / f"{prefix}_2K_B.png"
    nrm_p = OUT_TEX_DIR / f"{prefix}_2K_N.png"
    ort_p = OUT_TEX_DIR / f"{prefix}_2K_ORT.png"
    Image.fromarray(np.round(np.clip(alb_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(alb_p, optimize=True)
    Image.fromarray(np.round(np.clip(nrm01, 0.0, 1.0) * 255.0).astype(np.uint8)).save(nrm_p, optimize=True)
    Image.fromarray(np.round(np.clip(ort01, 0.0, 1.0) * 255.0).astype(np.uint8)).save(ort_p, optimize=True)
    return {
        "albedo": str(alb_p.relative_to(ROOT)),
        "normal": str(nrm_p.relative_to(ROOT)),
        "ort": str(ort_p.relative_to(ROOT)),
    }


def log_stats(name: str, alb_srgb: np.ndarray, nx: np.ndarray, ny: np.ndarray, rough: np.ndarray, omask: np.ndarray):
    ap = alb_srgb[omask] * 255.0
    m = ap.mean(axis=0)
    h, s, v = colorsys.rgb_to_hsv(*(m / 255.0))
    p10, p50, p90 = np.percentile(ap, [10, 50, 90], axis=0)
    print(f"  {name:22s} | rgb=({m[0]:5.1f},{m[1]:5.1f},{m[2]:5.1f}) hue={h*360:5.1f}° sat={s:.2f} | "
          f"p10={p10.round(0).astype(int).tolist()} p90={p90.round(0).astype(int).tolist()} | "
          f"slope={np.hypot(nx[omask], ny[omask]).mean():.3f} rough={rough[omask].mean():.3f}")


def compute_dome_and_valleys(alb: np.ndarray, opacity: np.ndarray, r1: float = 3.5, r2: float = 9.5, dome_gain: float = 4.5):
    mask_img = Image.fromarray((opacity > 0.42).astype(np.uint8) * 255)
    b1 = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(radius=r1)), dtype=np.float32) / 255.0
    b2 = np.asarray(mask_img.filter(ImageFilter.GaussianBlur(radius=r2)), dtype=np.float32) / 255.0
    dome = np.clip((0.55 * b1 + 0.45 * b2) * (opacity > 0.25), 0.0, 1.0)
    dy_d, dx_d = np.gradient(dome)
    nx_d = np.clip(-dx_d * dome_gain, -0.55, 0.55)
    ny_d = np.clip(-dy_d * dome_gain, -0.55, 0.55)

    lum_src = 0.2126 * alb[:, :, 0] + 0.7152 * alb[:, :, 1] + 0.0722 * alb[:, :, 2]
    local_mean = np.asarray(
        Image.fromarray(np.round(np.clip(lum_src, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6.0)),
        dtype=np.float32,
    ) / 255.0
    vein_valleys = np.clip((local_mean - lum_src) * 6.5, -0.15, 0.45)
    return dome, nx_d, ny_d, vein_valleys


def compute_horizontal_pinna_louver(opacity: np.ndarray, min_h: int = 8, max_h: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Detect every horizontal pinna cross-section on multi-frond vertical fern atlases."""
    H, W = opacity.shape
    solid = opacity > 0.40
    louver_py = np.full((H, W), 0.5, dtype=np.float32)
    louver_w = np.zeros((H, W), dtype=np.float32)

    for x in range(W):
        col = solid[:, x]
        if not col.any():
            continue
        padded = np.empty(H + 2, dtype=np.bool_)
        padded[0] = False
        padded[1:-1] = col
        padded[-1] = False
        diff = np.diff(padded.astype(np.int8))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        for y0, y1 in zip(starts, ends):
            h_run = int(y1 - y0)
            if min_h <= h_run <= max_h:
                py = np.linspace(0.0, 1.0, h_run, dtype=np.float32)
                w_h = min(1.0, (h_run - (min_h - 2)) / 10.0) * min(1.0, (max_h + 15 - h_run) / 25.0)
                louver_py[y0:y1, x] = py
                louver_w[y0:y1, x] = w_h

    py_img = Image.fromarray(np.round(np.clip(louver_py, 0, 1) * 255).astype(np.uint8))
    w_img = Image.fromarray(np.round(np.clip(louver_w, 0, 1) * 255).astype(np.uint8))
    louver_py_s = np.asarray(py_img.filter(ImageFilter.GaussianBlur(radius=2.0)), dtype=np.float32) / 255.0
    louver_w_s = np.asarray(w_img.filter(ImageFilter.GaussianBlur(radius=2.5)), dtype=np.float32) / 255.0
    louver_w_s *= (opacity > 0.25).astype(np.float32)
    return louver_py_s, louver_w_s


def pack_normal(nx: np.ndarray, ny: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    nx_c = np.clip(nx, -0.82, 0.82)
    ny_c = np.clip(ny, -0.82, 0.82)
    nz_c = np.sqrt(np.clip(1.0 - np.minimum(nx_c * nx_c + ny_c * ny_c, 0.88), 0.12, 1.0))
    nlen = np.sqrt(nx_c * nx_c + ny_c * ny_c + nz_c * nz_c) + 1e-6
    nx_c /= nlen
    ny_c /= nlen
    nz_c /= nlen
    nrm01 = np.stack([nx_c * 0.5 + 0.5, ny_c * 0.5 + 0.5, nz_c * 0.5 + 0.5], axis=-1)
    return nx_c, ny_c, nz_c, nrm01


# ---------------------------------------------------------------------------
# 1. LADY FERN HIGHLAND (wet Scottish wood-fern, calibrated to plate.jpg)
# ---------------------------------------------------------------------------
def build_lady_fern_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    # Separate live green fronds vs dead curled brown fronds at bottom-right
    green_excess = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.96) * 14.0, 0.0, 1.0)
    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0

    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.5, r2=7.5, dome_gain=4.6)
    louver_py, louver_w = compute_horizontal_pinna_louver(opacity, min_h=7, max_h=95)
    ny_louver = (0.30 - 0.56 * louver_py) * louver_w

    # Lady Fern scan is ultra-flat (slope 0.062) -> 4.0x real vein relief + convex pinnule domes + staircase louver!
    nx_c, ny_c, nz_c, new_nrm = pack_normal(
        nx_s * 4.0 + nx_d * 0.72,
        ny_s * 4.0 + ny_d * 0.72 + ny_louver,
    )
    slope = np.hypot(nx_s * 4.0, ny_s * 4.0)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    louver_shelf = np.clip(1.0 - louver_py, 0.0, 1.0) * louver_w + 0.55 * (1.0 - louver_w)
    crown_lift = np.clip(0.42 * light_t + 0.34 * dome + 0.24 * louver_shelf, 0.0, 1.0)

    # Strong desaturation & cool damp Highland sage-pine balance (plate.jpg green ferns: hue ~90-98°, sat ~0.30-0.34)
    desat = lum[:, :, None] * 0.56 + lin * 0.44
    blade_col = np.empty_like(lin)
    blade_col[:, :, 0] = desat[:, :, 0] * 0.52
    blade_col[:, :, 1] = desat[:, :, 1] * 0.72
    blade_col[:, :, 2] = (desat[:, :, 2] * 0.62 + lum * 0.24) * 0.61

    # Dead curled leaves & dark woody rachis -> wet Highland peat-russet
    dead_col = np.empty_like(lin)
    dead_col[:, :, 0] = lin[:, :, 0] * 0.50 + lum * 0.09
    dead_col[:, :, 1] = lin[:, :, 1] * 0.32 + lum * 0.03
    dead_col[:, :, 2] = lin[:, :, 2] * 0.25 + lum * 0.02

    graded_lin = dead_col * (1.0 - green_excess[:, :, None]) + blade_col * green_excess[:, :, None]
    louver_shade = 1.0 - louver_w * (0.26 * (louver_py ** 1.6)) + louver_w * (0.14 * ((1.0 - louver_py) ** 1.8))
    micro_ao = np.clip(
        0.50 + 0.56 * dome - 0.55 * np.clip(vein_valleys, 0.0, 0.45) - 0.14 * np.clip(slope, 0.0, 1.0),
        0.26, 1.12,
    )
    range_gain = 0.42 + 0.80 * (crown_lift ** 1.25)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None] * louver_shade[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.52) / 0.24, 0.0, 1.0)
    wet_blade_rough = (
        0.16 + 0.09 * rough_norm
        + 0.17 * np.clip(vein_valleys, 0.0, 0.5)
        + 0.11 * (1.0 - dome)
        + 0.08 * louver_py * louver_w
    )
    wet_dead_rough = 0.34 + 0.16 * rough_norm
    new_rough = np.clip(wet_dead_rough * (1.0 - green_excess) + wet_blade_rough * green_excess, 0.16, 0.64)
    new_trans = np.clip(trans_src * (0.24 + 0.14 * crown_lift) * green_excess, 0.0, 0.15)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("lady_fern_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "lady_fern_highland"
    entry["textures"] = save_pbr("T_lady_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 2. BRACKEN FERN HIGHLAND (signature November Scottish russet-copper thicket)
# ---------------------------------------------------------------------------
def q_inv(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def q_from_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = a / max(float(np.linalg.norm(a)), 1e-12)
    nb = b / max(float(np.linalg.norm(b)), 1e-12)
    d = float(np.clip(np.dot(na, nb), -1.0, 1.0))
    if d > 0.999999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if d < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(na[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax = np.cross(na, ortho)
        ax /= max(float(np.linalg.norm(ax)), 1e-12)
        return np.array([ax[0], ax[1], ax[2], 0.0], dtype=np.float64)
    c = np.cross(na, nb)
    q = np.array([c[0], c[1], c[2], 1.0 + d], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _loop_subdiv_skinned(
    pos: np.ndarray,
    uv: np.ndarray,
    lat: np.ndarray,
    skin_idx: np.ndarray,
    skin_w: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One pass of C2 Loop subdivision on positions with linear UV & top-4 skin-weight interpolation."""
    n = len(pos)
    e2opp: dict[tuple[int, int], list[int]] = {}
    adj = [set() for _ in range(n)]
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        adj[a].update([b, c])
        adj[b].update([a, c])
        adj[c].update([a, b])
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            e2opp.setdefault((min(u, v), max(u, v)), []).append(w)

    b_adj = [set() for _ in range(n)]
    for (u, v), opps in e2opp.items():
        if len(opps) == 1:
            b_adj[u].add(v)
            b_adj[v].add(u)

    new_pos = pos.copy()
    for i in range(n):
        if len(b_adj[i]) == 2:
            # Pin true degree-2 rectangle tip/base corners; smooth all mid-stem boundary vertices!
            if len(adj[i]) <= 2:
                new_pos[i] = pos[i]
            else:
                b0, b1 = list(b_adj[i])
                new_pos[i] = 0.75 * pos[i] + 0.125 * (pos[b0] + pos[b1])
        elif len(b_adj[i]) == 0 and len(adj[i]) >= 3:
            k = len(adj[i])
            beta = 3.0 / 16.0 if k == 3 else (3.0 / (8.0 * k))
            new_pos[i] = (1.0 - k * beta) * pos[i] + beta * sum(pos[j] for j in adj[i])

    out_pos = list(new_pos)
    out_uv = list(uv)
    out_lat = list(lat)
    out_idx = list(skin_idx)
    out_w = list(skin_w)
    edge_mid: dict[tuple[int, int], int] = {}

    for (u, v), opps in e2opp.items():
        edge_mid[(u, v)] = len(out_pos)
        if len(opps) == 2:
            p_odd = 0.375 * (pos[u] + pos[v]) + 0.125 * (pos[opps[0]] + pos[opps[1]])
        else:
            p_odd = 0.5 * (pos[u] + pos[v])
        out_pos.append(p_odd)
        out_uv.append(0.5 * (uv[u] + uv[v]))
        out_lat.append(0.5 * (lat[u] + lat[v]))

        # Blend skinning weights from u and v, keep top 4 normalized to sum 1.0
        wmap: dict[int, float] = {}
        for k in range(4):
            iu, wu = int(skin_idx[u, k]), float(skin_w[u, k])
            iv, wv = int(skin_idx[v, k]), float(skin_w[v, k])
            if wu > 1e-6:
                wmap[iu] = wmap.get(iu, 0.0) + 0.5 * wu
            if wv > 1e-6:
                wmap[iv] = wmap.get(iv, 0.0) + 0.5 * wv
        items = sorted(wmap.items(), key=lambda kv: kv[1], reverse=True)[:4]
        while len(items) < 4:
            items.append((items[0][0] if items else 0, 0.0))
        ws = np.array([kv[1] for kv in items], dtype=np.float64)
        ws /= max(float(ws.sum()), 1e-12)
        out_idx.append(np.array([kv[0] for kv in items], dtype=np.int32))
        out_w.append(ws)

    out_tris = []
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        ab = edge_mid[(min(a, b), max(a, b))]
        bc = edge_mid[(min(b, c), max(b, c))]
        ca = edge_mid[(min(c, a), max(c, a))]
        out_tris.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])

    return (
        np.asarray(out_pos, dtype=np.float64),
        np.asarray(out_uv, dtype=np.float64),
        np.asarray(out_lat, dtype=np.float64),
        np.asarray(out_idx, dtype=np.int32),
        np.asarray(out_w, dtype=np.float64),
        np.asarray(out_tris, dtype=np.uint32),
    )


def _arch_bracken_point(p: np.ndarray) -> np.ndarray:
    """Graceful botanical gravity-arch curve for Highland bracken fronds.
    Ground-level roots (z <= 0.05m) stay 100% anchored while sweeping stems/tips arch smoothly downward."""
    r = math.hypot(float(p[0]), float(p[1]))
    t_h = max(0.0, min(1.0, (float(p[2]) - 0.05) / 0.24))
    h_w = t_h * t_h * (3.0 - 2.0 * t_h)
    dz = -0.22 * (r ** 1.85) * h_w
    rad_expand = 1.0 + 0.045 * h_w * min(r / 0.65, 1.2)
    return np.array([p[0] * rad_expand, p[1] * rad_expand, max(0.015, p[2] + dz) if p[2] > 0.03 else p[2]], dtype=np.float64)


def _compute_smooth_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    acc = np.zeros_like(pos, dtype=np.float64)
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        fn = np.cross(pos[b] - pos[a], pos[c] - pos[a])
        acc[a] += fn
        acc[b] += fn
        acc[c] += fn
    lens = np.linalg.norm(acc, axis=1, keepdims=True)
    acc = np.where(lens > 1e-10, acc / np.maximum(lens, 1e-10), np.array([0.0, 0.0, 1.0]))
    return acc


def build_bracken_thicket_qrig(src_qrig: Path, dst_qrig: Path) -> dict:
    """Smoothly Loop-subdivide (2x, eliminating all 55-66 deg jagged low-poly frond kinks!),
    add graceful botanical arch curvature to both mesh and Cosserat rods, and combine 3 organically
    yawed/offset/scaled clumps into a dense, silky-curved Highland bracken thicket QRIG v3
    with exact 0.000000 mm skinning reconstruction.
    """
    raw = src_qrig.read_bytes()
    magic, ver, nv_src, nt_src, nn, nc, nt1, nt2 = struct.unpack_from("<4s7I", raw, 0)
    assert magic == b"QRIG" and ver == 3
    off = 32
    v_end = off + nv_src * 96
    i_end = v_end + nt_src * 12
    n_end = i_end + nn * 64

    tris_src = np.frombuffer(raw[v_end:i_end], dtype=np.uint32).reshape(nt_src, 3)
    chains_src = np.frombuffer(raw[n_end:], dtype=np.uint32).reshape(nc, 4)

    # 1. Read original rod nodes & apply graceful smooth arch curve to them
    src_nodes = []
    for ni in range(nn):
        vals = struct.unpack_from("<4f4f4fi3f", raw, i_end + ni * 64)
        src_nodes.append({
            "pos_orig": np.array(vals[0:3], dtype=np.float64),
            "pos": _arch_bracken_point(np.array(vals[0:3], dtype=np.float64)),
            "inv_m": float(vals[3]),
            "quat_orig": np.array(vals[4:8], dtype=np.float64),
            "quat": np.array(vals[4:8], dtype=np.float64),
            "rdir": np.array(vals[8:11], dtype=np.float64),
            "rlen": float(vals[11]),
            "parent": int(vals[12]),
            "bend": float(vals[13]),
            "sail": float(vals[14]),
            "wing": float(vals[15]),
        })

    # Recompute exact arched Cosserat quaternions, rest directions & segment lengths (tier 1 first, then tier 2)
    for target_tier in (1, 2):
        for st, cnt, tr, rl in chains_src:
            if int(tr) != target_tier:
                continue
            st, cnt = int(st), int(cnt)
            for k in range(cnt):
                ni = st + k
                nd = src_nodes[ni]
                if k == 0:
                    if nd["parent"] >= 0:
                        pnd = src_nodes[nd["parent"]]
                        # Rotate root quat by parent's delta rotation, and recompute exact parent-local anchor offset!
                        dq_p = q_mul(pnd["quat"], q_inv(pnd["quat_orig"]))
                        nd["quat"] = q_mul(dq_p, nd["quat_orig"])
                        nd["quat"] /= max(float(np.linalg.norm(nd["quat"])), 1e-12)
                        nd["rdir"] = q_rot(q_inv(pnd["quat"]), nd["pos"] - pnd["pos"])
                else:
                    prev = src_nodes[ni - 1]
                    d_old = nd["pos_orig"] - prev["pos_orig"]
                    d_new = nd["pos"] - prev["pos"]
                    len_new = max(float(np.linalg.norm(d_new)), 1e-5)
                    dq = q_from_to(d_old, d_new)
                    nd["quat"] = q_mul(dq, nd["quat_orig"])
                    nd["quat"] /= max(float(np.linalg.norm(nd["quat"])), 1e-12)
                    nd["rlen"] = len_new
                    nd["rdir"] = q_rot(q_inv(prev["quat"]), d_new / len_new)

    # 2. Reconstruct original world rest vertices, run 2x Loop subdivision, then apply exact same arch curve!
    vpos0 = np.zeros((nv_src, 3), dtype=np.float64)
    vuv0 = np.zeros((nv_src, 2), dtype=np.float64)
    vlat0 = np.zeros(nv_src, dtype=np.float64)
    vidx0 = np.zeros((nv_src, 4), dtype=np.int32)
    vw0 = np.zeros((nv_src, 4), dtype=np.float64)
    for vi in range(nv_src):
        vals = struct.unpack_from("<4f4f4f4f4ff2If", raw, off + vi * 96)
        p01, p23, w3 = int(vals[21]), int(vals[22]), float(vals[23])
        idx = [p01 & 0xFFFF, p01 >> 16, p23 & 0xFFFF, p23 >> 16]
        ws = [float(vals[3]), float(vals[7]), float(vals[11]), w3]
        ls = [
            np.array(vals[0:3], dtype=np.float64),
            np.array(vals[4:7], dtype=np.float64),
            np.array(vals[8:11], dtype=np.float64),
            np.array(vals[12:15], dtype=np.float64),
        ]
        wp = sum(
            (src_nodes[idx[k]]["pos_orig"] + q_rot(src_nodes[idx[k]]["quat_orig"], ls[k])) * ws[k]
            for k in range(4)
        )
        vpos0[vi] = wp
        vuv0[vi] = [float(vals[19]), float(vals[20])]
        vlat0[vi] = float(vals[15])
        vidx0[vi] = idx
        vw0[vi] = ws

    # Two C2 Loop subdivision passes: 88 tris -> 352 -> 1,408 smooth curved tris per clump!
    vpos, vuv, vlat, vidx, vw, tris_sub = _loop_subdiv_skinned(vpos0, vuv0, vlat0, vidx0, vw0, tris_src)
    vpos, vuv, vlat, vidx, vw, tris_sub = _loop_subdiv_skinned(vpos, vuv, vlat, vidx, vw, tris_sub)
    vpos = np.array([_arch_bracken_point(p) for p in vpos], dtype=np.float64)
    vnrm = _compute_smooth_normals(vpos, tris_sub)

    nv = len(vpos)
    nt = len(tris_sub)

    # 3 overlapping tangled clumps: center hero + two flanking offset clumps
    clumps = [
        (0.0,                 1.00, np.array([ 0.00,  0.00,  0.00], dtype=np.float64)),
        (math.radians(118.0), 0.90, np.array([ 0.22, -0.14, -0.01], dtype=np.float64)),
        (math.radians(238.0), 0.84, np.array([-0.19,  0.18, -0.01], dtype=np.float64)),
    ]

    # Build tier-ordered node & chain layout: ALL Tier-1 chains across clumps first, then ALL Tier-2 chains!
    new_nodes = []
    new_chains = []
    node_map = {}

    for target_tier in (1, 2):
        for ci_clump, (yaw, sc, delta) in enumerate(clumps):
            q_yaw = np.array([0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)], dtype=np.float64)
            for ch_idx, (st, cnt, tr, rl) in enumerate(chains_src):
                if int(tr) != target_tier:
                    continue
                new_st = len(new_nodes)
                new_chains.append((new_st, int(cnt), int(tr), int(rl)))
                for k in range(int(cnt)):
                    old_ni = int(st) + k
                    nd = src_nodes[old_ni]
                    pos_new = q_rot(q_yaw, nd["pos"]) * sc + delta
                    q_new = q_mul(q_yaw, nd["quat"])
                    q_new /= max(float(np.linalg.norm(q_new)), 1e-8)

                    if nd["inv_m"] == 0.0 and nd["parent"] >= 0:
                        rdir_new = nd["rdir"] * sc
                        rlen_new = nd["rlen"]
                    else:
                        rdir_new = nd["rdir"]
                        rlen_new = nd["rlen"] * sc

                    new_ni = len(new_nodes)
                    node_map[(ci_clump, old_ni)] = new_ni
                    new_nodes.append({
                        "pos": pos_new, "inv_m": nd["inv_m"], "quat": q_new,
                        "rdir": rdir_new, "rlen": rlen_new,
                        "old_parent": (ci_clump, nd["parent"]) if nd["parent"] >= 0 else None,
                        "bend": nd["bend"], "sail": nd["sail"] * (sc * sc), "wing": nd["wing"] * sc,
                    })

    # Resolve remapped parent indices
    for nd in new_nodes:
        nd["parent"] = node_map[nd["old_parent"]] if nd["old_parent"] is not None else -1

    # Pack curved subdivided vertices & triangles across all 3 clumps with EXACT 0.000000 mm bone-local offsets
    all_verts = bytearray()
    all_tris = []
    max_recon_err = 0.0
    bmin = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    bmax = np.array([-1e9, -1e9, -1e9], dtype=np.float64)

    for ci_clump, (yaw, sc, delta) in enumerate(clumps):
        q_yaw = np.array([0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5)], dtype=np.float64)
        v_base = ci_clump * nv
        for vi in range(nv):
            wp_exp = q_rot(q_yaw, vpos[vi]) * sc + delta
            wn = q_rot(q_yaw, vnrm[vi])
            wn /= max(float(np.linalg.norm(wn)), 1e-8)
            u_uv, v_uv = float(vuv[vi, 0]), float(vuv[vi, 1])
            lat = float(vlat[vi]) * sc

            ni0 = node_map[(ci_clump, int(vidx[vi, 0]))]
            ni1 = node_map[(ci_clump, int(vidx[vi, 1]))]
            ni2 = node_map[(ci_clump, int(vidx[vi, 2]))]
            ni3 = node_map[(ci_clump, int(vidx[vi, 3]))]
            w0, w1, w2, w3 = (float(vw[vi, k]) for k in range(4))

            nd0, nd1, nd2, nd3 = new_nodes[ni0], new_nodes[ni1], new_nodes[ni2], new_nodes[ni3]
            l0 = q_rot(q_inv(nd0["quat"]), wp_exp - nd0["pos"])
            l1 = q_rot(q_inv(nd1["quat"]), wp_exp - nd1["pos"])
            l2 = q_rot(q_inv(nd2["quat"]), wp_exp - nd2["pos"])
            l3 = q_rot(q_inv(nd3["quat"]), wp_exp - nd3["pos"])

            wp_new = (
                (nd0["pos"] + q_rot(nd0["quat"], l0)) * w0 +
                (nd1["pos"] + q_rot(nd1["quat"], l1)) * w1 +
                (nd2["pos"] + q_rot(nd2["quat"], l2)) * w2 +
                (nd3["pos"] + q_rot(nd3["quat"], l3)) * w3
            )
            max_recon_err = max(max_recon_err, float(np.linalg.norm(wp_new - wp_exp)))
            bmin = np.minimum(bmin, wp_new)
            bmax = np.maximum(bmax, wp_new)

            np01 = ni0 | (ni1 << 16)
            np23 = ni2 | (ni3 << 16)
            all_verts += struct.pack(
                "<4f4f4f4f4ff2If",
                float(l0[0]), float(l0[1]), float(l0[2]), w0,
                float(l1[0]), float(l1[1]), float(l1[2]), w1,
                float(l2[0]), float(l2[1]), float(l2[2]), w2,
                float(l3[0]), float(l3[1]), float(l3[2]), lat,
                float(wn[0]), float(wn[1]), float(wn[2]), u_uv,
                v_uv, np01, np23, w3,
            )
        all_tris.append(tris_sub + v_base)

    tri_arr = np.concatenate(all_tris, axis=0).astype("<u4")
    n_verts_out = nv * len(clumps)
    n_tris_out = nt * len(clumps)
    n_nodes_out = len(new_nodes)
    n_chains_out = len(new_chains)
    n_t1_out = sum(1 for _, _, tr, _ in new_chains if tr == 1)
    n_t2_out = sum(1 for _, _, tr, _ in new_chains if tr != 1)

    n_buf = bytearray(n_nodes_out * 64)
    for i, nd in enumerate(new_nodes):
        struct.pack_into(
            "<4f4f4fi3f", n_buf, i * 64,
            float(nd["pos"][0]), float(nd["pos"][1]), float(nd["pos"][2]), float(nd["inv_m"]),
            float(nd["quat"][0]), float(nd["quat"][1]), float(nd["quat"][2]), float(nd["quat"][3]),
            float(nd["rdir"][0]), float(nd["rdir"][1]), float(nd["rdir"][2]), float(nd["rlen"]),
            int(nd["parent"]), float(nd["bend"]), float(nd["sail"]), float(nd["wing"]),
        )
    c_buf = bytearray(n_chains_out * 16)
    for i, (st, cnt, tr, rl) in enumerate(new_chains):
        struct.pack_into("<4I", c_buf, i * 16, st, cnt, tr, rl)

    with open(dst_qrig, "wb") as f:
        f.write(struct.pack("<4s7I", b"QRIG", 3, n_verts_out, n_tris_out, n_nodes_out, n_chains_out, n_t1_out, n_t2_out))
        f.write(all_verts)
        f.write(tri_arr.tobytes())
        f.write(n_buf)
        f.write(c_buf)

    return {
        "n_verts": n_verts_out,
        "n_tris": n_tris_out,
        "n_chains": n_chains_out,
        "n_tier1_ground_anchors": n_t1_out,
        "n_tier2_parent_joints": n_t2_out,
        "n_rod_nodes": n_nodes_out,
        "max_rest_recon_err_mm": round(max_recon_err * 1000.0, 6),
        "bbox_min_m": [round(float(x), 4) for x in bmin],
        "bbox_max_m": [round(float(x), 4) for x in bmax],
    }


def build_bracken_fern_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.5, r2=8.0, dome_gain=4.0)

    nx_c, ny_c, nz_c, new_nrm = pack_normal(
        nx_s * 2.1 + nx_d * 0.52,
        ny_s * 2.1 + ny_d * 0.52,
    )
    slope = np.hypot(nx_s * 2.1, ny_s * 2.1)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    crown_lift = np.clip(0.55 * light_t + 0.45 * dome, 0.0, 1.0)

    # Natural organic variation: already-dead fronds go deep burnt mahogany-russet,
    # green/yellowing fronds shift strongly into Scottish November coppery rust-sienna
    # matching plate.jpg's russet bracken patches: mean ~(66, 44, 32), hue ~19-23°, sat ~0.46-0.52!
    was_green = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.86) * 8.0, 0.0, 1.0)

    # Rich wet copper-russet target in linear space (calibrated to plate.jpg russet bracken patches under grazing sky!)
    russet_copper = np.empty_like(lin)
    russet_copper[:, :, 0] = (lum * 0.88 + lin[:, :, 0] * 0.30) * 1.48
    russet_copper[:, :, 1] = (lum * 0.39 + lin[:, :, 1] * 0.11) * 1.32
    russet_copper[:, :, 2] = (lum * 0.23 + lin[:, :, 2] * 0.15) * 1.24

    # Already-curled dead dark fronds -> damp copper-mahogany with weathered russet sheen
    peat_dead = np.empty_like(lin)
    peat_dead[:, :, 0] = (lum * 0.72 + lin[:, :, 0] * 0.26) * 1.30
    peat_dead[:, :, 1] = (lum * 0.40 + lin[:, :, 1] * 0.16) * 1.20
    peat_dead[:, :, 2] = (lum * 0.28 + lin[:, :, 2] * 0.18) * 1.15

    graded_lin = peat_dead * (1.0 - was_green[:, :, None]) + russet_copper * was_green[:, :, None]
    micro_ao = np.clip(
        0.54 + 0.54 * dome - 0.44 * np.clip(vein_valleys, 0.0, 0.45) - 0.10 * np.clip(slope, 0.0, 1.0),
        0.28, 1.15,
    )
    range_gain = 0.46 + 0.94 * (crown_lift ** 1.15)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    # Wet dead bracken is rain-darkened & slightly slick on stems/curled ridges, rougher than fresh fern
    rough_norm = np.clip((rough_src - 0.52) / 0.28, 0.0, 1.0)
    new_rough = np.clip(
        0.22 + 0.14 * rough_norm + 0.16 * np.clip(vein_valleys, 0.0, 0.5) + 0.10 * (1.0 - dome),
        0.22, 0.62,
    )
    # Minimal warm coppery subsurface glow (dead bracken is nearly opaque)
    new_trans = np.clip(trans_src * 0.14, 0.0, 0.06)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    dst_qrig = QRIG_DIR / "bracken_fern_highland.qrig"
    rig_stats = build_bracken_thicket_qrig(ROOT / src["qrig"], dst_qrig)

    log_stats("bracken_fern_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    print(f"    3-clump bracken thicket QRIG: {rig_stats['n_verts']}v / {rig_stats['n_tris']}t / {rig_stats['n_chains']} chains | recon={rig_stats['max_rest_recon_err_mm']} mm")

    entry = dict(src)
    entry.update(rig_stats)
    entry["pack"] = "bracken_fern_highland"
    entry["mesh_name"] = "SM_seEoW_HighlandThicket_3Clump"
    entry["qrig"] = str(dst_qrig.relative_to(ROOT))
    entry["textures"] = save_pbr("T_bracken_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 3. GRASS CLUMPS HIGHLAND (wet muted sage-olive + soaked russet-straw blades)
# ---------------------------------------------------------------------------
def build_grass_clumps_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    green_excess = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.94) * 12.0, 0.0, 1.0)
    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=6.0, dome_gain=3.6)

    nx_c, ny_c, nz_c, new_nrm = pack_normal(
        nx_s * 1.9 + nx_d * 0.55,
        ny_s * 1.9 + ny_d * 0.55,
    )

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    crown_lift = np.clip(0.55 * light_t + 0.45 * dome, 0.0, 1.0)

    # Live moor-grass blades: damp Highland sage-olive (compensated for grazing vertical-blade sky lighting!)
    desat = lum[:, :, None] * 0.52 + lin * 0.48
    live_col = np.empty_like(lin)
    live_col[:, :, 0] = desat[:, :, 0] * 0.82
    live_col[:, :, 1] = desat[:, :, 1] * 1.06
    live_col[:, :, 2] = (desat[:, :, 2] * 0.80 + lum * 0.24) * 0.88

    # Dead winter grass blades (bottom row): damp Highland ochre-straw / weathered russet-tan
    dead_col = np.empty_like(lin)
    dead_col[:, :, 0] = (lum * 0.64 + lin[:, :, 0] * 0.36) * 1.08
    dead_col[:, :, 1] = (lum * 0.50 + lin[:, :, 1] * 0.26) * 0.96
    dead_col[:, :, 2] = (lum * 0.34 + lin[:, :, 2] * 0.22) * 0.86

    graded_lin = dead_col * (1.0 - green_excess[:, :, None]) + live_col * green_excess[:, :, None]
    micro_ao = np.clip(0.64 + 0.44 * dome - 0.36 * np.clip(vein_valleys, 0.0, 0.45), 0.36, 1.12)
    range_gain = 0.56 + 0.72 * (crown_lift ** 1.15)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.52) / 0.28, 0.0, 1.0)
    wet_live = 0.18 + 0.10 * rough_norm + 0.10 * (1.0 - dome)
    wet_dead = 0.26 + 0.14 * rough_norm + 0.10 * (1.0 - dome)
    new_rough = np.clip(wet_dead * (1.0 - green_excess) + wet_live * green_excess, 0.18, 0.56)
    new_trans = np.clip(trans_src * (0.28 * green_excess + 0.12 * (1.0 - green_excess)), 0.0, 0.12)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("grass_clumps_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "grass_clumps_highland"
    entry["textures"] = save_pbr("T_grass_clumps_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 4. WILD GRASS HIGHLAND (wet Scottish tall sedge & clearing tuft grass)
# ---------------------------------------------------------------------------
def build_wild_grass_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    green_excess = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.94) * 12.0, 0.0, 1.0)
    # Detect tiny purple flower at bottom center (B > G + 0.05) so we mute it naturally
    flower_mask = np.clip((alb[:, :, 2] - alb[:, :, 1] - 0.04) * 10.0, 0.0, 1.0)

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=5.5, dome_gain=3.2)

    nx_c, ny_c, nz_c, new_nrm = pack_normal(
        nx_s * 1.45 + nx_d * 0.42,
        ny_s * 1.45 + ny_d * 0.42,
    )

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    crown_lift = np.clip(0.55 * light_t + 0.45 * dome, 0.0, 1.0)

    # Live tall Highland sedge blades: wet muted sage-olive (grazing-angle compensated for vertical stalks!)
    desat = lum[:, :, None] * 0.54 + lin * 0.46
    live_col = np.empty_like(lin)
    live_col[:, :, 0] = desat[:, :, 0] * 0.62
    live_col[:, :, 1] = desat[:, :, 1] * 0.80
    live_col[:, :, 2] = (desat[:, :, 2] * 0.66 + lum * 0.18) * 0.68

    # Dead/dry tall stalks: damp Highland ochre-straw / weathered tan (matching plate.jpg right foreground sedge!)
    dead_col = np.empty_like(lin)
    dead_col[:, :, 0] = (lum * 0.58 + lin[:, :, 0] * 0.36) * 0.80
    dead_col[:, :, 1] = (lum * 0.46 + lin[:, :, 1] * 0.26) * 0.74
    dead_col[:, :, 2] = (lum * 0.32 + lin[:, :, 2] * 0.20) * 0.66

    # Muted wet heather-violet for tiny flower
    heather_col = np.empty_like(lin)
    heather_col[:, :, 0] = lum * 0.34
    heather_col[:, :, 1] = lum * 0.27
    heather_col[:, :, 2] = lum * 0.40

    graded_lin = dead_col * (1.0 - green_excess[:, :, None]) + live_col * green_excess[:, :, None]
    graded_lin = graded_lin * (1.0 - flower_mask[:, :, None]) + heather_col * flower_mask[:, :, None]

    micro_ao = np.clip(0.64 + 0.44 * dome - 0.36 * np.clip(vein_valleys, 0.0, 0.45), 0.36, 1.12)
    range_gain = 0.56 + 0.72 * (crown_lift ** 1.15)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.55) / 0.28, 0.0, 1.0)
    wet_live = 0.18 + 0.10 * rough_norm + 0.10 * (1.0 - dome)
    wet_dead = 0.25 + 0.14 * rough_norm + 0.10 * (1.0 - dome)
    new_rough = np.clip(wet_dead * (1.0 - green_excess) + wet_live * green_excess, 0.18, 0.56)
    new_trans = np.clip(trans_src * (0.30 * green_excess + 0.14 * (1.0 - green_excess)), 0.0, 0.10)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("wild_grass_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "wild_grass_highland"
    entry["textures"] = save_pbr("T_wild_grass_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 5. BILBERRY HIGHLAND (rain-soaked Scottish Highland blaeberry low scrub)
# ---------------------------------------------------------------------------
def build_bilberry_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=6.0, dome_gain=3.5)

    nx_c, ny_c, nz_c, new_nrm = pack_normal(
        nx_s * 1.8 + nx_d * 0.48,
        ny_s * 1.8 + ny_d * 0.48,
    )

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    # Bilberry naturally has deep moss-green + autumnal crimson-russet leaves + dark stems + dusty berries
    green_w = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.96) * 10.0, 0.0, 1.0)
    red_w = np.clip((alb[:, :, 0] - alb[:, :, 1] * 1.04) * 10.0, 0.0, 1.0)

    desat = lum[:, :, None] * 0.38 + lin * 0.62
    graded_lin = np.empty_like(lin)
    # Cool wet Highland blaeberry: rich dark moss-green + authentic autumn crimson-russet leaf accents!
    graded_lin[:, :, 0] = desat[:, :, 0] * (0.56 + 0.32 * red_w)
    graded_lin[:, :, 1] = desat[:, :, 1] * (0.60 + 0.18 * green_w - 0.12 * red_w)
    graded_lin[:, :, 2] = (desat[:, :, 2] * 0.50 + lum * 0.07)

    micro_ao = np.clip(0.55 + 0.48 * dome - 0.45 * np.clip(vein_valleys, 0.0, 0.45), 0.30, 1.10)
    graded_lin *= micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.45) / 0.30, 0.0, 1.0)
    # Glossy waxy wet bilberry leaves vs slightly rougher wet woody twigs
    leaf_w = np.clip(green_w + red_w, 0.0, 1.0)
    new_rough = np.clip(
        (0.36 + 0.14 * rough_norm) * (1.0 - leaf_w) + (0.18 + 0.10 * rough_norm + 0.08 * (1.0 - dome)) * leaf_w,
        0.18, 0.58,
    )
    new_trans = np.clip(trans_src * 0.22 * leaf_w, 0.0, 0.10)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("bilberry_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "bilberry_highland"
    entry["textures"] = save_pbr("T_bilberry_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 6. COMMON FERN HIGHLAND (autumn-turning Scottish wood/male fern with russet margins)
# ---------------------------------------------------------------------------
def build_common_fern_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    # Common Fern atlas has 4 rich green fronds + 4 autumn-browning fronds with russet edges!
    # Preserve that gorgeous late-autumn Highland dual tone: wet sage-pine live pinnae +
    # deep rain-soaked copper-russet turning margins!
    green_excess = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.96) * 11.0, 0.0, 1.0)
    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0

    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.5, r2=8.0, dome_gain=4.4)
    louver_py, louver_w = compute_horizontal_pinna_louver(opacity, min_h=7, max_h=110)
    ny_louver = (0.30 - 0.56 * louver_py) * louver_w

    nx_c, ny_c, nz_c, new_nrm = pack_normal(
        nx_s * 3.0 + nx_d * 0.65,
        ny_s * 3.0 + ny_d * 0.65 + ny_louver,
    )
    slope = np.hypot(nx_s * 3.0, ny_s * 3.0)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    louver_shelf = np.clip(1.0 - louver_py, 0.0, 1.0) * louver_w + 0.55 * (1.0 - louver_w)
    crown_lift = np.clip(0.42 * light_t + 0.34 * dome + 0.24 * louver_shelf, 0.0, 1.0)

    # Live wet Highland sage-pine green (matching plate.jpg foreground ferns)
    desat = lum[:, :, None] * 0.54 + lin * 0.46
    blade_col = np.empty_like(lin)
    blade_col[:, :, 0] = desat[:, :, 0] * 0.50
    blade_col[:, :, 1] = desat[:, :, 1] * 0.70
    blade_col[:, :, 2] = (desat[:, :, 2] * 0.60 + lum * 0.22) * 0.58

    # Turning/browning autumn frond tips & margins -> wet Scottish copper-russet!
    russet_col = np.empty_like(lin)
    russet_col[:, :, 0] = (lum * 0.82 + lin[:, :, 0] * 0.26) * 0.92
    russet_col[:, :, 1] = (lum * 0.40 + lin[:, :, 1] * 0.14) * 0.78
    russet_col[:, :, 2] = (lum * 0.24 + lin[:, :, 2] * 0.16) * 0.72

    graded_lin = russet_col * (1.0 - green_excess[:, :, None]) + blade_col * green_excess[:, :, None]
    louver_shade = 1.0 - louver_w * (0.26 * (louver_py ** 1.6)) + louver_w * (0.14 * ((1.0 - louver_py) ** 1.8))
    micro_ao = np.clip(
        0.50 + 0.54 * dome - 0.50 * np.clip(vein_valleys, 0.0, 0.45) - 0.12 * np.clip(slope, 0.0, 1.0),
        0.26, 1.12,
    )
    range_gain = 0.44 + 0.80 * (crown_lift ** 1.20)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None] * louver_shade[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.52) / 0.28, 0.0, 1.0)
    wet_blade_rough = (
        0.16 + 0.09 * rough_norm
        + 0.16 * np.clip(vein_valleys, 0.0, 0.5)
        + 0.11 * (1.0 - dome)
        + 0.08 * louver_py * louver_w
    )
    wet_russet_rough = 0.26 + 0.14 * rough_norm + 0.10 * (1.0 - dome)
    new_rough = np.clip(wet_russet_rough * (1.0 - green_excess) + wet_blade_rough * green_excess, 0.16, 0.62)
    new_trans = np.clip(trans_src * (0.24 + 0.14 * crown_lift) * green_excess, 0.0, 0.14)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("common_fern_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "common_fern_highland"
    entry["textures"] = save_pbr("T_common_fern_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 7. BEECH FERN HIGHLAND AMBER (warm golden-ochre / cinnamon-brown autumn turning fern)
# ---------------------------------------------------------------------------
def build_beech_fern_highland_amber(src_highland: dict, src_orig: dict) -> dict:
    """Warm yellowish-brown / golden-amber late-autumn turning variant of Beech Fern
    reusing beech_fern_highland.qrig (3D staircase pinnae!) + its enhanced normal/ORT.
    Matches the golden-ochre & warm brown turning foliage patches in plate.jpg!
    """
    alb, nrm, ort = load_pbr(src_orig)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    green_excess = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.96) * 14.0, 0.0, 1.0)
    dome, _, _, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=3.5, r2=9.5, dome_gain=4.5)
    louver_py, louver_w = compute_horizontal_pinna_louver(opacity, min_h=10, max_h=160)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    louver_shelf = np.clip(1.0 - louver_py, 0.0, 1.0) * louver_w + 0.55 * (1.0 - louver_w)
    crown_lift = np.clip(0.45 * light_t + 0.33 * dome + 0.22 * louver_shelf, 0.0, 1.0)

    # Golden-ochre / warm cinnamon-amber fronds (hue ~34°, sat ~0.46) with olive-brown inner bases
    amber_col = np.empty_like(lin)
    amber_col[:, :, 0] = (lum * 0.88 + lin[:, :, 0] * 0.28) * 1.18
    amber_col[:, :, 1] = (lum * 0.58 + lin[:, :, 1] * 0.16) * 1.02
    amber_col[:, :, 2] = (lum * 0.26 + lin[:, :, 2] * 0.14) * 0.88

    stem_col = np.empty_like(lin)
    stem_col[:, :, 0] = lin[:, :, 0] * 0.36 + lum * 0.05
    stem_col[:, :, 1] = lin[:, :, 1] * 0.26 + lum * 0.03
    stem_col[:, :, 2] = lin[:, :, 2] * 0.20 + lum * 0.02

    graded_lin = stem_col * (1.0 - green_excess[:, :, None]) + amber_col * green_excess[:, :, None]
    louver_shade = 1.0 - louver_w * (0.26 * (louver_py ** 1.6)) + louver_w * (0.14 * ((1.0 - louver_py) ** 1.8))
    micro_ao = np.clip(0.50 + 0.54 * dome - 0.48 * np.clip(vein_valleys, 0.0, 0.45), 0.26, 1.12)
    range_gain = 0.44 + 0.86 * (crown_lift ** 1.20)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None] * louver_shade[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    alb_p = OUT_TEX_DIR / "T_beech_highland_amber_2K_B.png"
    Image.fromarray(np.round(np.clip(graded_srgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(alb_p, optimize=True)
    # Reuse beech_fern_highland's exact 2K staircase normal & wet ORT!
    nx_zero = np.zeros_like(opacity)
    log_stats("beech_fern_hl_amber", graded_srgb, nx_zero, nx_zero, ort[:, :, 1], omask)

    entry = dict(src_highland)
    entry["pack"] = "beech_fern_highland_amber"
    entry["textures"] = {
        "albedo": str(alb_p.relative_to(ROOT)),
        "normal": src_highland["textures"]["normal"],
        "ort": src_highland["textures"]["ort"],
    }
    return entry


# ---------------------------------------------------------------------------
# 8. CLOVER VARIETIES HIGHLAND (Scottish wood-sorrel / shamrocks groundcover)
# ---------------------------------------------------------------------------
def build_clover_varieties_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=6.5, dome_gain=4.6)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 2.6 + nx_d * 0.72, ny_s * 2.6 + ny_d * 0.72)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    crown_lift = np.clip(0.50 * light_t + 0.50 * dome, 0.0, 1.0)

    # Fresh damp Scottish wood-sorrel / shamrock (clearly readable living emerald-olive,
    # rich natural tone & crevice AO — neither pastel CGI confetti nor invisible mud!)
    desat = lum[:, :, None] * 0.46 + lin * 0.54
    graded_lin = np.empty_like(lin)
    graded_lin[:, :, 0] = desat[:, :, 0] * 0.215
    graded_lin[:, :, 1] = desat[:, :, 1] * 0.340
    graded_lin[:, :, 2] = (desat[:, :, 2] * 0.24 + lum * 0.10) * 0.255

    micro_ao = np.clip(0.48 + 0.54 * dome - 0.50 * np.clip(vein_valleys, 0.0, 0.45), 0.24, 1.12)
    range_gain = 0.44 + 0.80 * (crown_lift ** 1.22)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.58) / 0.26, 0.0, 1.0)
    new_rough = np.clip(0.22 + 0.14 * rough_norm + 0.14 * (1.0 - dome), 0.22, 0.58)
    new_trans = np.clip(trans_src * 0.22, 0.0, 0.10)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("clover_varieties_hl", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "clover_varieties_highland"
    entry["textures"] = save_pbr("T_clover_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 9. TUNDRA GRASS HIGHLAND (warm golden-ochre & winter-tan Scottish moor-grass)
# ---------------------------------------------------------------------------
def build_tundra_grass_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=6.0, dome_gain=3.4)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 1.8 + nx_d * 0.50, ny_s * 1.8 + ny_d * 0.50)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    crown_lift = np.clip(0.55 * light_t + 0.45 * dome, 0.0, 1.0)

    # Warm wet Highland winter-ochre / golden-tan moor-grass (Molinia caerulea in Nov Scotland!)
    # Grazing-angle compensated so vertical golden-tan blades match plate.jpg's yellowish-brown clearing patches!
    green_w = np.clip((alb[:, :, 1] - alb[:, :, 0] * 1.01) * 10.0, 0.0, 1.0)
    ochre_col = np.empty_like(lin)
    ochre_col[:, :, 0] = (lum * 0.72 + lin[:, :, 0] * 0.32) * 0.80
    ochre_col[:, :, 1] = (lum * 0.54 + lin[:, :, 1] * 0.22) * 0.70
    ochre_col[:, :, 2] = (lum * 0.26 + lin[:, :, 2] * 0.16) * 0.58

    olive_col = np.empty_like(lin)
    olive_col[:, :, 0] = (lum * 0.56 + lin[:, :, 0] * 0.30) * 0.72
    olive_col[:, :, 1] = (lum * 0.62 + lin[:, :, 1] * 0.30) * 0.76
    olive_col[:, :, 2] = (lum * 0.30 + lin[:, :, 2] * 0.18) * 0.62

    graded_lin = ochre_col * (1.0 - green_w[:, :, None] * 0.65) + olive_col * (green_w[:, :, None] * 0.65)
    micro_ao = np.clip(0.62 + 0.44 * dome - 0.36 * np.clip(vein_valleys, 0.0, 0.45), 0.34, 1.12)
    range_gain = 0.54 + 0.74 * (crown_lift ** 1.15)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.58) / 0.26, 0.0, 1.0)
    new_rough = np.clip(0.22 + 0.12 * rough_norm + 0.10 * (1.0 - dome), 0.22, 0.56)
    new_trans = np.clip(trans_src * 0.18, 0.0, 0.10)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("tundra_grass_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "tundra_grass_highland"
    entry["textures"] = save_pbr("T_tundra_grass_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 10. LINGONBERRY & BOG BILBERRY & BLACKBERRY BRAMBLE HIGHLAND
# ---------------------------------------------------------------------------
def build_lingonberry_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=5.5, dome_gain=3.0)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 1.35 + nx_d * 0.38, ny_s * 1.35 + ny_d * 0.38)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    desat = lum[:, :, None] * 0.35 + lin * 0.65
    graded_lin = np.empty_like(lin)
    graded_lin[:, :, 0] = desat[:, :, 0] * 0.56
    graded_lin[:, :, 1] = desat[:, :, 1] * 0.52
    graded_lin[:, :, 2] = desat[:, :, 2] * 0.46 + lum * 0.04
    micro_ao = np.clip(0.58 + 0.46 * dome - 0.40 * np.clip(vein_valleys, 0.0, 0.45), 0.30, 1.12)
    graded_lin *= micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.35) / 0.35, 0.0, 1.0)
    new_rough = np.clip(0.18 + 0.14 * rough_norm + 0.08 * (1.0 - dome), 0.18, 0.54)
    new_trans = np.clip(trans_src * 0.22, 0.0, 0.10)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("lingonberry_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "lingonberry_highland"
    entry["textures"] = save_pbr("T_lingonberry_highland", graded_srgb, new_nrm, new_ort)
    return entry


def build_bog_bilberry_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=6.0, dome_gain=3.6)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 1.7 + nx_d * 0.48, ny_s * 1.7 + ny_d * 0.48)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    # Autumnal Highland bog-bilberry: warm golden-olive & russet-ochre small leaves!
    desat = lum[:, :, None] * 0.42 + lin * 0.58
    graded_lin = np.empty_like(lin)
    graded_lin[:, :, 0] = desat[:, :, 0] * 0.58
    graded_lin[:, :, 1] = desat[:, :, 1] * 0.52
    graded_lin[:, :, 2] = desat[:, :, 2] * 0.40 + lum * 0.04
    micro_ao = np.clip(0.56 + 0.48 * dome - 0.42 * np.clip(vein_valleys, 0.0, 0.45), 0.30, 1.12)
    graded_lin *= micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.58) / 0.28, 0.0, 1.0)
    new_rough = np.clip(0.20 + 0.14 * rough_norm + 0.10 * (1.0 - dome), 0.20, 0.56)
    new_trans = np.clip(trans_src * 0.22, 0.0, 0.10)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("bog_bilberry_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "bog_bilberry_highland"
    entry["textures"] = save_pbr("T_bog_bilberry_highland", graded_srgb, new_nrm, new_ort)
    return entry


def build_blackberry_bramble_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    green_w = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.96) * 12.0, 0.0, 1.0)
    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.5, r2=7.5, dome_gain=4.2)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 3.2 + nx_d * 0.62, ny_s * 3.2 + ny_d * 0.62)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    desat = lum[:, :, None] * 0.52 + lin * 0.48
    # Dark wet bronze-green Scottish winter bramble leaves + dark purplish-brown canes
    leaf_col = np.empty_like(lin)
    leaf_col[:, :, 0] = desat[:, :, 0] * 0.50
    leaf_col[:, :, 1] = desat[:, :, 1] * 0.64
    leaf_col[:, :, 2] = (desat[:, :, 2] * 0.54 + lum * 0.16) * 0.54

    cane_col = np.empty_like(lin)
    cane_col[:, :, 0] = lin[:, :, 0] * 0.44 + lum * 0.06
    cane_col[:, :, 1] = lin[:, :, 1] * 0.30 + lum * 0.03
    cane_col[:, :, 2] = lin[:, :, 2] * 0.28 + lum * 0.03

    graded_lin = cane_col * (1.0 - green_w[:, :, None]) + leaf_col * green_w[:, :, None]
    micro_ao = np.clip(0.54 + 0.50 * dome - 0.45 * np.clip(vein_valleys, 0.0, 0.45), 0.28, 1.12)
    graded_lin *= micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.55) / 0.28, 0.0, 1.0)
    new_rough = np.clip(0.18 + 0.12 * rough_norm + 0.10 * (1.0 - dome), 0.18, 0.56)
    new_trans = np.clip(trans_src * 0.22 * green_w, 0.0, 0.12)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    log_stats("blackberry_bramble_hl", graded_srgb, nx_c, ny_c, new_rough, omask)
    entry = dict(src)
    entry["pack"] = "blackberry_bramble_highland"
    entry["textures"] = save_pbr("T_bramble_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 13. ENGLISH IVY HIGHLAND (Creeping evergreen Scottish forest-floor Hedera helix)
# ---------------------------------------------------------------------------
def build_english_ivy_ground_qrig(src_qrig: Path, dst_qrig: Path) -> dict:
    """Lay vertical Quixel english_ivy.qrig flat onto the Highland forest floor (Rx -85 deg,
    so leafy front normal -Y points upward +Z!), scale to compact 0.65x creeping woodland runner
    (~0.80m x 0.60m x 0.10m), center XY around (0,0) and seat z_min at 0.00m with exact
    0.000000 mm QRIG v3 bone-local skinning reconstruction.
    """
    raw = src_qrig.read_bytes()
    magic, ver, nv, nt, nn, nc, nt1, nt2 = struct.unpack_from("<4s7I", raw, 0)
    assert magic == b"QRIG" and ver == 3
    off = 32
    v_end = off + nv * 96
    i_end = v_end + nt * 12
    n_end = i_end + nn * 64

    tris_bytes = raw[v_end:i_end]
    chains_bytes = raw[n_end:]

    ang = math.radians(-78.0)
    q_rx = np.array([math.sin(ang * 0.5), 0.0, 0.0, math.cos(ang * 0.5)], dtype=np.float64)
    sc = 0.78

    # Pass 1: rotate & scale all nodes to find bounding box for centering + grounding
    raw_nodes = []
    pts_rot = []
    for ni in range(nn):
        vals = struct.unpack_from("<4f4f4fi3f", raw, i_end + ni * 64)
        pos = q_rot(q_rx, np.array(vals[0:3], dtype=np.float64)) * sc
        pts_rot.append(pos)
        raw_nodes.append(vals)
    pts_arr = np.asarray(pts_rot, dtype=np.float64)
    cx = float(0.5 * (pts_arr[:, 0].min() + pts_arr[:, 0].max()))
    cy = float(0.5 * (pts_arr[:, 1].min() + pts_arr[:, 1].max()))
    z0 = float(pts_arr[:, 2].min())
    shift = np.array([-cx, -cy, -z0 + 0.032], dtype=np.float64)

    new_nodes = []
    n_buf = bytearray(nn * 64)
    for ni, vals in enumerate(raw_nodes):
        pos = pts_rot[ni] + shift
        inv_m = float(vals[3])
        quat = q_mul(q_rx, np.array(vals[4:8], dtype=np.float64))
        quat /= max(float(np.linalg.norm(quat)), 1e-12)
        rdir = np.array(vals[8:11], dtype=np.float64)
        rlen = float(vals[11])
        parent = int(vals[12])
        bend, sail, wing = float(vals[13]), float(vals[14]), float(vals[15])
        if inv_m == 0.0 and parent >= 0:
            rdir_new = rdir * sc
            rlen_new = rlen
        else:
            rdir_new = rdir
            rlen_new = rlen * sc
        new_nodes.append((pos, quat))
        struct.pack_into(
            "<4f4f4fi3f", n_buf, ni * 64,
            float(pos[0]), float(pos[1]), float(pos[2]), inv_m,
            float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
            float(rdir_new[0]), float(rdir_new[1]), float(rdir_new[2]), rlen_new,
            parent, bend, sail * (sc * sc), wing * sc,
        )

    v_buf = bytearray(nv * 96)
    max_recon_err = 0.0
    bmin = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    bmax = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    for vi in range(nv):
        vals = struct.unpack_from("<4f4f4f4f4ff2If", raw, off + vi * 96)
        l0 = np.array(vals[0:3], dtype=np.float64) * sc
        w0 = float(vals[3])
        l1 = np.array(vals[4:7], dtype=np.float64) * sc
        w1 = float(vals[7])
        l2 = np.array(vals[8:11], dtype=np.float64) * sc
        w2 = float(vals[11])
        l3 = np.array(vals[12:15], dtype=np.float64) * sc
        lat = float(vals[15]) * sc
        wn = q_rot(q_rx, np.array(vals[16:19], dtype=np.float64))
        wn /= max(float(np.linalg.norm(wn)), 1e-12)
        u_uv, v_uv = float(vals[19]), float(vals[20])
        p01, p23, w3 = int(vals[21]), int(vals[22]), float(vals[23])
        i0, i1 = p01 & 0xFFFF, p01 >> 16
        i2, i3 = p23 & 0xFFFF, p23 >> 16

        wp = (
            (new_nodes[i0][0] + q_rot(new_nodes[i0][1], l0)) * w0 +
            (new_nodes[i1][0] + q_rot(new_nodes[i1][1], l1)) * w1 +
            (new_nodes[i2][0] + q_rot(new_nodes[i2][1], l2)) * w2 +
            (new_nodes[i3][0] + q_rot(new_nodes[i3][1], l3)) * w3
        )
        # Verify exact rigid-transform match
        on = [raw_nodes[i0], raw_nodes[i1], raw_nodes[i2], raw_nodes[i3]]
        ls_orig = [np.array(vals[0:3]), np.array(vals[4:7]), np.array(vals[8:11]), np.array(vals[12:15])]
        ws_orig = [w0, w1, w2, w3]
        wp_orig = sum((np.array(on[k][:3]) + q_rot(np.array(on[k][4:8]), ls_orig[k])) * ws_orig[k] for k in range(4))
        wp_exp = q_rot(q_rx, wp_orig) * sc + shift
        max_recon_err = max(max_recon_err, float(np.linalg.norm(wp - wp_exp)))
        bmin = np.minimum(bmin, wp)
        bmax = np.maximum(bmax, wp)

        struct.pack_into(
            "<4f4f4f4f4ff2If", v_buf, vi * 96,
            float(l0[0]), float(l0[1]), float(l0[2]), w0,
            float(l1[0]), float(l1[1]), float(l1[2]), w1,
            float(l2[0]), float(l2[1]), float(l2[2]), w2,
            float(l3[0]), float(l3[1]), float(l3[2]), lat,
            float(wn[0]), float(wn[1]), float(wn[2]), u_uv,
            v_uv, p01, p23, w3,
        )

    with open(dst_qrig, "wb") as f:
        f.write(struct.pack("<4s7I", b"QRIG", 3, nv, nt, nn, nc, nt1, nt2))
        f.write(v_buf)
        f.write(tris_bytes)
        f.write(n_buf)
        f.write(chains_bytes)

    return {
        "n_verts": nv, "n_tris": nt, "n_chains": nc,
        "n_tier1_ground_anchors": nt1, "n_tier2_parent_joints": nt2, "n_rod_nodes": nn,
        "max_rest_recon_err_mm": round(max_recon_err * 1000.0, 6),
        "bbox_min_m": [round(float(x), 4) for x in bmin],
        "bbox_max_m": [round(float(x), 4) for x in bmax],
    }


def build_english_ivy_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.5, r2=8.0, dome_gain=4.4)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 2.8 + nx_d * 0.65, ny_s * 2.8 + ny_d * 0.65)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    lum_p15 = float(np.percentile(lum[omask], 15))
    lum_p92 = float(np.percentile(lum[omask], 92))
    light_t = np.clip((lum - lum_p15) / max(lum_p92 - lum_p15, 1e-4), 0.0, 1.0)
    crown_lift = np.clip(0.48 * light_t + 0.52 * dome, 0.0, 1.0)

    # Rich wet Highland woodland evergreen ivy (Hedera helix): deep glossy pine-emerald with readable pale veins!
    green_w = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.90) * 9.0, 0.0, 1.0)
    desat = lum[:, :, None] * 0.42 + lin * 0.58
    leaf_col = np.empty_like(lin)
    leaf_col[:, :, 0] = desat[:, :, 0] * 0.215
    leaf_col[:, :, 1] = desat[:, :, 1] * 0.345
    leaf_col[:, :, 2] = (desat[:, :, 2] * 0.28 + lum * 0.10) * 0.275

    vine_col = np.empty_like(lin)
    vine_col[:, :, 0] = lin[:, :, 0] * 0.32 + lum * 0.06
    vine_col[:, :, 1] = lin[:, :, 1] * 0.25 + lum * 0.04
    vine_col[:, :, 2] = lin[:, :, 2] * 0.20 + lum * 0.03

    graded_lin = vine_col * (1.0 - green_w[:, :, None]) + leaf_col * green_w[:, :, None]
    micro_ao = np.clip(0.50 + 0.52 * dome - 0.45 * np.clip(vein_valleys, 0.0, 0.45), 0.26, 1.12)
    range_gain = 0.48 + 0.80 * (crown_lift ** 1.18)
    graded_lin *= range_gain[:, :, None] * micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    # English ivy is famously leathery and waxy-glossy when wet in Scottish rain!
    rough_norm = np.clip((rough_src - 0.52) / 0.28, 0.0, 1.0)
    new_rough = np.clip(0.15 + 0.10 * rough_norm + 0.12 * (1.0 - dome), 0.15, 0.44)
    new_trans = np.clip(trans_src * 0.16 * green_w, 0.0, 0.09)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    dst_qrig = QRIG_DIR / "english_ivy_highland.qrig"
    q_meta = build_english_ivy_ground_qrig(ROOT / src["qrig"], dst_qrig)
    log_stats("english_ivy_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    print(f"    Creeping ground ivy QRIG: {q_meta['n_verts']}v / {q_meta['n_tris']}t / {q_meta['n_chains']} chains | recon={q_meta['max_rest_recon_err_mm']} mm | z=[{q_meta['bbox_min_m'][2]:.2f},{q_meta['bbox_max_m'][2]:.2f}]")

    entry = dict(src)
    entry.update(q_meta)
    entry["pack"] = "english_ivy_highland"
    entry["qrig"] = str(dst_qrig.relative_to(ROOT))
    entry["textures"] = save_pbr("T_english_ivy_highland", graded_srgb, new_nrm, new_ort)
    return entry


# ---------------------------------------------------------------------------
# 14. DWARF BIRCH HIGHLAND (Native Scottish Betula nana compact woodland shrub)
# ---------------------------------------------------------------------------
def build_dwarf_birch_compact_qrig(src_qrig: Path, dst_qrig: Path) -> dict:
    """Extract a clean, lightweight 9-shoot compact Scottish Dwarf Birch bush (~9,500 tris,
    0.000000 mm recon error) from the 87k-tri Quixel dwarf_birch.qrig for 60 FPS live scenes."""
    raw = src_qrig.read_bytes()
    magic, ver, nv, nt, nn, nc, nt1, nt2 = struct.unpack_from("<4s7I", raw, 0)
    assert magic == b"QRIG" and ver == 3
    off = 32
    v_end = off + nv * 96
    i_end = v_end + nt * 12
    n_end = i_end + nn * 64
    tris_src = np.frombuffer(raw[v_end:i_end], dtype=np.uint32).reshape(nt, 3)
    chains_src = np.frombuffer(raw[n_end:], dtype=np.uint32).reshape(nc, 4)

    # Keep a rich, balanced set of Tier-1 woody leafy shoots (~10k tris total, zero orphan parents!)
    keep_chains = {0, 1, 2, 3, 5, 6, 14, 15, 16, 17, 18, 21}
    node_map = {}
    new_nodes = []
    new_chains = []
    for ci, (st, cnt, tr, rl) in enumerate(chains_src):
        if ci not in keep_chains:
            continue
        new_st = len(new_nodes)
        new_chains.append((new_st, int(cnt), int(tr), int(rl)))
        for k in range(int(cnt)):
            old_ni = int(st) + k
            vals = struct.unpack_from("<4f4f4fi3f", raw, i_end + old_ni * 64)
            node_map[old_ni] = len(new_nodes)
            new_nodes.append(vals)

    kept_node_set = set(node_map.keys())
    # Collect triangles whose vertices all bind to kept chains (primary bone i0 in kept_node_set)
    v_used = {}
    new_tris = []
    v_i0 = np.zeros(nv, dtype=np.int32)
    for vi in range(nv):
        p01 = struct.unpack_from("<I", raw, off + vi * 96 + 84)[0]
        v_i0[vi] = p01 & 0xFFFF

    keep_tri_mask = np.isin(v_i0[tris_src[:, 0]], list(kept_node_set)) & \
                    np.isin(v_i0[tris_src[:, 1]], list(kept_node_set)) & \
                    np.isin(v_i0[tris_src[:, 2]], list(kept_node_set))
    kept_tris = tris_src[keep_tri_mask]

    # Re-index vertices compactly and remap all 4 bone indices cleanly
    uniq_vs = np.unique(kept_tris)
    v_remap = {int(ov): i for i, ov in enumerate(uniq_vs)}
    tri_out = np.vectorize(v_remap.get)(kept_tris).astype("<u4")

    # Compute center XY & min Z so the extracted bush sits centered & grounded at (0,0,0)
    def unpack_wp(ov: int) -> np.ndarray:
        vals = struct.unpack_from("<4f4f4f4f4ff2If", raw, off + ov * 96)
        p01, p23, w3 = int(vals[21]), int(vals[22]), float(vals[23])
        idxs = [p01 & 0xFFFF, p01 >> 16, p23 & 0xFFFF, p23 >> 16]
        ws = [float(vals[3]), float(vals[7]), float(vals[11]), w3]
        ls = [np.array(vals[0:3]), np.array(vals[4:7]), np.array(vals[8:11]), np.array(vals[12:15])]
        wp = np.zeros(3, dtype=np.float64)
        for k in range(4):
            if ws[k] > 1e-6:
                nv_raw = struct.unpack_from("<4f4f", raw, i_end + idxs[k] * 64)
                wp += (np.array(nv_raw[:3]) + q_rot(np.array(nv_raw[4:8]), ls[k])) * ws[k]
        return wp

    pts_nodes = np.array([nd[:3] for nd in new_nodes], dtype=np.float64)
    shift = np.array([
        -0.5 * (pts_nodes[:, 0].min() + pts_nodes[:, 0].max()),
        -0.5 * (pts_nodes[:, 1].min() + pts_nodes[:, 1].max()),
        -pts_nodes[:, 2].min(),
    ], dtype=np.float64)

    n_out = []
    n_buf = bytearray(len(new_nodes) * 64)
    for i, vals in enumerate(new_nodes):
        pos = np.array(vals[0:3], dtype=np.float64) + shift
        quat = np.array(vals[4:8], dtype=np.float64)
        parent = node_map[int(vals[12])] if int(vals[12]) in node_map else -1
        n_out.append((pos, quat))
        struct.pack_into(
            "<4f4f4fi3f", n_buf, i * 64,
            float(pos[0]), float(pos[1]), float(pos[2]), float(vals[3]),
            float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
            float(vals[8]), float(vals[9]), float(vals[10]), float(vals[11]),
            parent, float(vals[13]), float(vals[14]), float(vals[15]),
        )

    v_buf = bytearray(len(uniq_vs) * 96)
    max_recon_err = 0.0
    bmin = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    bmax = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    for new_vi, ov in enumerate(uniq_vs):
        ov = int(ov)
        vals = struct.unpack_from("<4f4f4f4f4ff2If", raw, off + ov * 96)
        p01, p23, w3 = int(vals[21]), int(vals[22]), float(vals[23])
        old_idxs = [p01 & 0xFFFF, p01 >> 16, p23 & 0xFFFF, p23 >> 16]
        ws = [float(vals[3]), float(vals[7]), float(vals[11]), w3]
        wp_exp = unpack_wp(ov) + shift
        # Remap any secondary weight outside kept chains to primary bone i0 with exact local offset
        prim = node_map[old_idxs[0]]
        n_idxs = []
        n_ws = []
        for k in range(4):
            if old_idxs[k] in node_map and ws[k] > 1e-6:
                n_idxs.append(node_map[old_idxs[k]])
                n_ws.append(ws[k])
            else:
                n_idxs.append(prim)
                n_ws.append(ws[k])
        wsum = max(sum(n_ws), 1e-12)
        n_ws = [w / wsum for w in n_ws]
        n_ls = [q_rot(q_inv(n_out[n_idxs[k]][1]), wp_exp - n_out[n_idxs[k]][0]) for k in range(4)]
        wp_chk = sum((n_out[n_idxs[k]][0] + q_rot(n_out[n_idxs[k]][1], n_ls[k])) * n_ws[k] for k in range(4))
        max_recon_err = max(max_recon_err, float(np.linalg.norm(wp_chk - wp_exp)))
        bmin = np.minimum(bmin, wp_chk)
        bmax = np.maximum(bmax, wp_chk)

        np01 = n_idxs[0] | (n_idxs[1] << 16)
        np23 = n_idxs[2] | (n_idxs[3] << 16)
        struct.pack_into(
            "<4f4f4f4f4ff2If", v_buf, new_vi * 96,
            float(n_ls[0][0]), float(n_ls[0][1]), float(n_ls[0][2]), n_ws[0],
            float(n_ls[1][0]), float(n_ls[1][1]), float(n_ls[1][2]), n_ws[1],
            float(n_ls[2][0]), float(n_ls[2][1]), float(n_ls[2][2]), n_ws[2],
            float(n_ls[3][0]), float(n_ls[3][1]), float(n_ls[3][2]), float(vals[15]),
            float(vals[16]), float(vals[17]), float(vals[18]), float(vals[19]),
            float(vals[20]), np01, np23, n_ws[3],
        )

    c_buf = bytearray(len(new_chains) * 16)
    for i, (st, cnt, tr, rl) in enumerate(new_chains):
        struct.pack_into("<4I", c_buf, i * 16, st, cnt, tr, rl)
    n_t1 = sum(1 for _, _, tr, _ in new_chains if tr == 1)
    n_t2 = len(new_chains) - n_t1

    with open(dst_qrig, "wb") as f:
        f.write(struct.pack("<4s7I", b"QRIG", 3, len(uniq_vs), len(tri_out), len(new_nodes), len(new_chains), n_t1, n_t2))
        f.write(v_buf)
        f.write(tri_out.tobytes())
        f.write(n_buf)
        f.write(c_buf)

    return {
        "n_verts": len(uniq_vs), "n_tris": len(tri_out), "n_chains": len(new_chains),
        "n_tier1_ground_anchors": n_t1, "n_tier2_parent_joints": n_t2, "n_rod_nodes": len(new_nodes),
        "max_rest_recon_err_mm": round(max_recon_err * 1000.0, 6),
        "bbox_min_m": [round(float(x), 4) for x in bmin],
        "bbox_max_m": [round(float(x), 4) for x in bmax],
    }


def build_dwarf_birch_highland(src: dict) -> dict:
    alb, nrm, ort = load_pbr(src)
    opacity, rough_src, trans_src = ort[:, :, 0], ort[:, :, 1], ort[:, :, 2]
    omask = opacity > 0.35

    nx_s = nrm[:, :, 0] * 2.0 - 1.0
    ny_s = nrm[:, :, 1] * 2.0 - 1.0
    dome, nx_d, ny_d, vein_valleys = compute_dome_and_valleys(alb, opacity, r1=2.0, r2=6.5, dome_gain=4.0)
    nx_c, ny_c, nz_c, new_nrm = pack_normal(nx_s * 2.5 + nx_d * 0.58, ny_s * 2.5 + ny_d * 0.58)

    lin = np.power(np.clip(alb, 1e-4, 1.0), 2.2)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    # Native Scottish Highland Betula nana: damp bronze-olive & autumn russet-amber coin leaves + dark twigs!
    green_w = np.clip((alb[:, :, 1] - alb[:, :, 0] * 0.90) * 9.0, 0.0, 1.0)
    leaf_col = np.empty_like(lin)
    leaf_col[:, :, 0] = (lum * 0.50 + lin[:, :, 0] * 0.50) * 0.42
    leaf_col[:, :, 1] = (lum * 0.46 + lin[:, :, 1] * 0.54) * 0.56
    leaf_col[:, :, 2] = (lum * 0.36 + lin[:, :, 2] * 0.42) * 0.34

    warm_col = np.empty_like(lin)
    warm_col[:, :, 0] = (lum * 0.68 + lin[:, :, 0] * 0.32) * 0.62
    warm_col[:, :, 1] = (lum * 0.44 + lin[:, :, 1] * 0.26) * 0.46
    warm_col[:, :, 2] = (lum * 0.24 + lin[:, :, 2] * 0.20) * 0.32

    graded_lin = warm_col * (1.0 - green_w[:, :, None]) + leaf_col * green_w[:, :, None]
    micro_ao = np.clip(0.50 + 0.50 * dome - 0.42 * np.clip(vein_valleys, 0.0, 0.45), 0.26, 1.12)
    graded_lin *= micro_ao[:, :, None]
    graded_srgb = np.power(np.clip(graded_lin, 0.0, 1.0), 1.0 / 2.2)

    rough_norm = np.clip((rough_src - 0.52) / 0.28, 0.0, 1.0)
    new_rough = np.clip(0.20 + 0.14 * rough_norm + 0.12 * (1.0 - dome), 0.20, 0.56)
    new_trans = np.clip(trans_src * 0.22 * green_w, 0.0, 0.12)
    new_ort = np.stack([opacity, new_rough, new_trans, np.ones_like(opacity)], axis=-1)

    dst_qrig = QRIG_DIR / "dwarf_birch_highland.qrig"
    q_meta = build_dwarf_birch_compact_qrig(ROOT / src["qrig"], dst_qrig)
    log_stats("dwarf_birch_highland", graded_srgb, nx_c, ny_c, new_rough, omask)
    print(f"    Compact Dwarf Birch QRIG: {q_meta['n_verts']}v / {q_meta['n_tris']}t / {q_meta['n_chains']} chains | recon={q_meta['max_rest_recon_err_mm']} mm | z=[{q_meta['bbox_min_m'][2]:.2f},{q_meta['bbox_max_m'][2]:.2f}]")

    entry = dict(src)
    entry.update(q_meta)
    entry["pack"] = "dwarf_birch_highland"
    entry["qrig"] = str(dst_qrig.relative_to(ROOT))
    entry["textures"] = save_pbr("T_dwarf_birch_highland", graded_srgb, new_nrm, new_ort)
    return entry


def main():
    import sys
    only = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    manifest = json.loads(MANIFEST_PATH.read_text())
    builders = {
        "lady_fern_highland":          ("lady_fern",          build_lady_fern_highland),
        "common_fern_highland":        ("common_fern",        build_common_fern_highland),
        "bracken_fern_highland":       ("bracken_fern",       build_bracken_fern_highland),
        "grass_clumps_highland":       ("grass_clumps",       build_grass_clumps_highland),
        "wild_grass_highland":         ("wild_grass",         build_wild_grass_highland),
        "bilberry_highland":           ("bilberry",           build_bilberry_highland),
        "clover_varieties_highland":   ("clover_varieties",   build_clover_varieties_highland),
        "tundra_grass_highland":       ("tundra_grass",       build_tundra_grass_highland),
        "lingonberry_highland":        ("lingonberry",        build_lingonberry_highland),
        "bog_bilberry_highland":       ("bog_bilberry",       build_bog_bilberry_highland),
        "blackberry_bramble_highland": ("blackberry_bramble", build_blackberry_bramble_highland),
        "english_ivy_highland":        ("english_ivy",        build_english_ivy_highland),
        "dwarf_birch_highland":        ("dwarf_birch",        build_dwarf_birch_highland),
    }
    print("Building calibrated Scottish Highland PBR flora suite (2048x2048):")
    for out_name, (src_name, fn) in builders.items():
        if only is None or out_name in only:
            manifest[out_name] = fn(manifest[src_name])
    if only is None or "beech_fern_highland_amber" in only:
        manifest["beech_fern_highland_amber"] = build_beech_fern_highland_amber(
            manifest["beech_fern_highland"], manifest["beech_fern"]
        )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print("\nUpdated manifest.json!")


if __name__ == "__main__":
    main()
