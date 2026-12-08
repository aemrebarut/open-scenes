"""Botany judge: scores every experiment the runner produced, against gates and against REAL photographs.

  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I harness/judges/botany.py scenes/03-forest-house [--ids A,B] [--no-dino]
        [--top 20] [--bench web_bench.json]
  (from this machine: harness/scene botany-judge 03)

Reads   <scene>/experiments/<id>/{overcast,porch,headlight,headlight_dry,backlight,macro,skyline,silhouette,
        skyline_silhouette,classes,dark,shadow_gt,shadow_ref}.png, deep_shadow.npz, scene_stats.json, metrics.json,
        runtime/botany_modes.json, work/specimen.json
        <scene>/botany_catalog/references/** (real photographs, licence and author in manifest.json /
        catalog_manifest.json) and references/plate_crops (the plate itself)
Writes  <exp>/judge.json, <exp>/vs_real.jpg (candidate beside real photographs of the same species)
        <scene>/experiments/leaderboard.json, <scene>/experiments/top20_<k>.jpg, <scene>/experiments/fixtures.json

Blocks (each 0..1, with the measured values and the rule that produced the score):
  silhouette  macro high-frequency energy, edge complexity, long straight edges (flat-card stair steps),
              halo / colour fringe at the leaf edge against bright sky (skyline render)
  optical     neon chroma, wet/dry highlight ratio (headlight vs headlight_dry), plastic highlights when dry,
              emission in the dark render, backlit transmission hue (chlorophyll yellow-green, not neon)
  shadow      the engine's 4-bin estimator (mirrored from web/botany_webgpu.js) against sorted per-ray hits traced
              in Cycles' scene: ground receivers gate at median <= 0.02 and p95 <= 0.05 absolute transmittance;
              the single weighted-mean estimator ("scaling trap") is scored alongside and must lose
  dynamics    Warp modal fit: f1, damping, wet sag and gust tip displacement against literature ranges, fit R^2
  performance runtime triangles, splats and bytes against a per-plant budget (frame time measured only with --bench)
  realism     against real photographs of the species: DINOv2 cosine normalised by the real-vs-real ceiling,
              radial FFT high-frequency ratio, CIELAB distribution distance, wet micro-glint fraction; each reported
              with the real set's 5-95 % range and size. No pixel-wise metric: a real photo never shares our view.
Hard rejects (rank after every passing candidate): procedural-noise masks, emission, UV-warp or Perlin code in the
engine or generators, missing renders.
"""
import argparse, json, math, os, re, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
TILE = 320

# ------------------------------------------------------------------------------------------------ reference mapping
SUBJECT_REFS = {
    "S1_buckler_fern": ["hero_broad_buckler_fern", "l3_dryopteris_dilatata", "S1_buckler_fern"],
    "S2_sitka_sapling": ["hero_sitka_spruce_sapling", "l5_picea_sitchensis_sapling", "S2_sitka_sapling"],
    "S4_moss_rock_duff": ["hero_feather_moss", "hero_sphagnum_moss", "S4_moss_rock_duff"],
    "S5_bracken_tussock_mix": ["hero_bracken_senescent", "S5_bracken_tussock_mix"],
}
SPECIES_REFS = {"lady_fern": ["hero_lady_fern", "hero_broad_buckler_fern"], "molinia_tuft": ["hero_purple_moor_grass", "hero_common_bent_grass", "hero_soft_rush"],
                "bracken": ["hero_bracken_senescent"], "moss_cushion": ["hero_feather_moss", "hero_sphagnum_moss"]}
PLATE_CROP = {"S1_buckler_fern": "bot_ref_crop1_fg_buckler_fern.jpg", "S2_sitka_sapling": "bot_ref_crop3_right_sitka_sapling.jpg",
              "S4_moss_rock_duff": "bot_ref_crop2_fg_center_fern_moss.jpg", "S5_bracken_tussock_mix": "bot_ref_crop2_fg_center_fern_moss.jpg"}
SUBJECT_ARCH = {"S1_buckler_fern": "fern", "S2_sitka_sapling": "sitka", "S4_moss_rock_duff": "moss", "S5_bracken_tussock_mix": "fern"}
# literature ranges for wet woody/fern foliage (not measured on this site): f1 Hz, damping ratio, sag/L, gust tip/L
DYN_RANGE = {"fern": {"f1": (0.7, 4.0), "zeta": (0.03, 0.35), "sag": 0.25, "gust": 0.45},
             "sitka": {"f1": (1.0, 6.0), "zeta": (0.03, 0.30), "sag": 0.15, "gust": 0.30},
             "moss": {"f1": (0.0, 99.0), "zeta": (0.0, 9.0), "sag": 9.0, "gust": 9.0}}
BUDGET = {"tris": 400_000, "splats": 300_000, "bytes": 64 << 20}     # per plant, assumed (the master plan sets the scene total)


# ------------------------------------------------------------------------------------------------ image helpers
def load(p, mode="RGB"):
    p = Path(p)
    return np.asarray(Image.open(p).convert(mode), np.float32) / 255.0 if p.exists() else None


def lin(s): return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def lab(rgb):
    """sRGB (0..1) -> CIELAB D65."""
    l = lin(rgb)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = l @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def luma(rgb): return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def dilate(m, r):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(m.astype(np.uint8), k) > 0


def erode(m, r):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.erode(m.astype(np.uint8), k) > 0


def bbox_crop(img, mask, pad=0.08, square=True):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0: return img
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0; s = max(h, w) if square else None
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    hh = (s if square else h) * (0.5 + pad); ww = (s if square else w) * (0.5 + pad)
    Y0, Y1 = int(max(0, cy - hh)), int(min(img.shape[0], cy + hh)); X0, X1 = int(max(0, cx - ww)), int(min(img.shape[1], cx + ww))
    return img[Y0:Y1, X0:X1]


def center_crop(img, frac=0.8):
    h, w = img.shape[:2]; s = int(min(h, w) * frac)
    return img[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]


def resize(img, n):
    return np.asarray(Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((n, n), Image.LANCZOS), np.float32) / 255


def fft_hf_ratio(img):
    """log10 of radially averaged power in 0.18-0.45 cycles/px over 0.03-0.18 (256 px luminance, Hann window)."""
    g = luma(resize(img, 256)); g = g - g.mean()
    w = np.outer(np.hanning(256), np.hanning(256))
    P = np.abs(np.fft.fftshift(np.fft.fft2(g * w))) ** 2
    yy, xx = np.mgrid[-128:128, -128:128]; r = np.hypot(yy, xx) / 256
    hi = P[(r >= 0.18) & (r < 0.45)].mean(); mid = P[(r >= 0.03) & (r < 0.18)].mean()
    return float(np.log10(hi / max(mid, 1e-12) + 1e-12))


def glint_frac(rgb, mask=None):
    L = lab(rgb); C = np.hypot(L[..., 1], L[..., 2])
    g = (L[..., 0] > 80) & (C < 15)
    return float(g[mask].mean()) if mask is not None and mask.any() else float(g.mean())


def lab_sample(rgb, mask=None, n=4000, seed=0):
    L = lab(rgb).reshape(-1, 3)
    if mask is not None: L = L[mask.reshape(-1)]
    if len(L) == 0: return np.zeros((1, 3))
    idx = np.random.default_rng(seed).choice(len(L), min(n, len(L)), replace=False)
    return L[idx]


def sliced_w(a, b, n=32, seed=0):
    """Sliced Wasserstein-1 between two Lab point sets (Lab units)."""
    rng = np.random.default_rng(seed); d = 0.0
    for _ in range(n):
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        pa, pb = np.sort(a @ v), np.sort(b @ v)
        q = np.linspace(0, 1, 200); d += np.abs(np.quantile(pa, q) - np.quantile(pb, q)).mean()
    return d / n


def vegetation_mask(rgb):
    """Real photos have no matte: keep pixels that read as plant (excess green or warm-brown chroma), centre-weighted."""
    L = lab(rgb); C = np.hypot(L[..., 1], L[..., 2])
    s = rgb.sum(-1) + 1e-6; exg = (2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
    return ((exg > 0.05) | ((C > 12) & (L[..., 2] > 5))) & (L[..., 0] > 8)


# ------------------------------------------------------------------------------------------------ DINOv2
class Dino:
    def __init__(self, enabled):
        self.ok = False
        if not enabled: return
        try:
            import torch
            from transformers import AutoModel
            os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.m = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True).to(self.dev).eval()
            self.ok = True
        except Exception as e:
            print("dinov2 unavailable:", repr(e)[:200], file=sys.stderr)

    def embed(self, imgs):
        if not self.ok or not imgs: return None
        t = self.torch
        x = np.stack([resize(i, 224) for i in imgs])
        x = (x - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        x = t.tensor(x.transpose(0, 3, 1, 2), dtype=t.float32, device=self.dev)
        with t.no_grad():
            o = self.m(pixel_values=x).last_hidden_state
        e = t.cat([o[:, 0], o[:, 1:].mean(1)], 1)
        e = t.nn.functional.normalize(e, dim=1)
        return e.cpu().numpy()


# ------------------------------------------------------------------------------------------------ references
class Refs:
    def __init__(self, scene, dino):
        self.base = scene / "botany_catalog/references"; self.dino = dino; self.cache = {}
        self.meta = {}
        for mf in ("manifest.json", "catalog_manifest.json"):
            try:
                m = json.loads((self.base / mf).read_text())
                subs = m.get("subjects", m) if isinstance(m, dict) else {}
                for k, v in subs.items():
                    for ph in (v.get("photos", []) if isinstance(v, dict) else []):
                        f = ph.get("file", "")
                        self.meta[f.split("references/", 1)[-1]] = {"author": ph.get("attribution") or ph.get("author"), "licence": ph.get("license") or ph.get("licence"),
                                                   "page": ph.get("page_url") or ph.get("page"), "place": ph.get("place") or (f"{ph.get('lat')},{ph.get('lng')}" if ph.get("lat") else None)}
            except Exception:
                pass

    def dirs_for(self, subject, species):
        out = []
        for d in SPECIES_REFS.get(species, []) + SUBJECT_REFS.get(subject, []):
            if d not in out and (self.base / d).is_dir(): out.append(d)
        return out

    def get(self, subject, species):
        key = (subject, species)
        if key in self.cache: return self.cache[key]
        files = []
        for d in self.dirs_for(subject, species):
            files += sorted(p for p in (self.base / d).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        files = files[:24]
        imgs, used = [], []
        for f in files:
            try:
                im = load(f)
                if im is None or min(im.shape[:2]) < 200: continue
                imgs.append(center_crop(im, 0.85)); used.append(f)
            except Exception:
                pass
        st = {"files": [str(f.relative_to(ROOT)) for f in used], "n": len(used), "dirs": self.dirs_for(subject, species)}
        if imgs:
            hf = [fft_hf_ratio(i) for i in imgs]
            gl = [glint_frac(i, vegetation_mask(i)) for i in imgs]
            labs = [lab_sample(i, vegetation_mask(i), 1500, k) for k, i in enumerate(imgs)]
            st.update(hf=hf, glint=gl, lab=np.concatenate(labs))
            st["veg_lum_med"] = float(np.median(np.concatenate([luma(lin(i))[vegetation_mask(i)] for i in imgs])))
            # real-vs-real Lab distance (each photo against the rest): the spread a candidate is measured in
            st["lab_rr"] = [sliced_w(labs[k], np.concatenate([l for j, l in enumerate(labs) if j != k] or [labs[k]])) for k in range(len(labs))]
            E = self.dino.embed(imgs)
            if E is not None:
                S = E @ E.T; n = len(E)
                st["emb"] = E
                st["dino_rr"] = [float((S[k].sum() - 1) / max(n - 1, 1)) for k in range(n)] if n > 1 else [1.0]
        pc = PLATE_CROP.get(subject)
        st["plate_crop"] = str((self.base / "plate_crops" / pc).relative_to(ROOT)) if pc and (self.base / "plate_crops" / pc).exists() else None
        st["imgs"] = imgs
        self.cache[key] = st
        return st


def band_score(x, vals, floor):
    """exp(-d^2/2) with d = distance of x from the real set's mean in units of its spread (spread >= floor)."""
    v = np.asarray(vals, float)
    if len(v) == 0: return None, None
    mu, sd = float(v.mean()), max(float(v.std()), floor)
    return float(math.exp(-0.5 * ((x - mu) / sd) ** 2)), [float(np.percentile(v, 5)), float(np.percentile(v, 95))]


# ------------------------------------------------------------------------------------------------ 4-bin estimator (mirror of WGSL)
def bin_edges(depths):
    """canopyEdges() in web/botany_webgpu.js: quantiles 1/25/50/75/99 %, padded 0.15 m, quantised to 5 cm, >= 5 cm apart."""
    z = np.sort(depths)
    q = lambda f: z[min(len(z) - 1, max(0, int(round(f * (len(z) - 1)))))]
    qt = lambda x: round(x / 0.05) * 0.05
    e = [qt(q(0.01) - 0.15), qt(q(0.25)), qt(q(0.5)), qt(q(0.75)), qt(q(0.99) + 0.15)]
    e[4] = max(e[4], e[0] + 0.2)
    for i in range(1, 5): e[i] = max(e[i], e[i - 1] + 0.05)
    return np.array(e)


def bin_index(e, z):  # binIndex()
    return np.where(z < e[1], 0, np.where(z < e[2], 1, np.where(z < e[3], 2, 3)))


def bin_cov(e, z):    # binCov(): bins in front 1, own bin linear fraction, behind 0
    e0, e1 = e[:4], e[1:]
    return np.clip((np.asarray(z)[..., None] - e0) / np.maximum(e1 - e0, 1e-3), 0, 1)


def hit_tau(c, t):    # fsBins / splat fs: tau = -ln(max(1e-4, 1 - c (1 - t)))
    return -np.log(np.maximum(1e-4, 1 - c[..., None] * (1 - t)))


def texel_bins(dep, valid, tau, pad=0.005):
    """Per-texel edges as in web/botany_webgpu.js texelBins(): [zmin - pad, zmax + pad] of the texel's thin tissue,
    split in four equal bins. Returns (a, w, B) with B[..., bin, rgb] the optical depth per bin."""
    big = 1e9
    zmin = np.where(valid, dep, big).min(-1); zmax = np.where(valid, dep, -big).max(-1)
    a = zmin - pad; w = np.maximum((zmax + pad - a) / 4, 1e-3)
    bi = np.clip(np.floor((dep - a[..., None]) / w[..., None]).astype(int), 0, 3)
    B = np.stack([(tau * ((bi == k) & valid)[..., None]).sum(-2) for k in range(4)], -2)
    return a, w, B


def texel_cov(a, w, z):
    e0 = a[..., None] + w[..., None] * np.arange(4)
    return np.clip((np.asarray(z)[..., None] - e0) / w[..., None], 0, 1)


def shadow_block(ds, stats):
    """Engine estimator (per-texel 4 bins) against sorted per-ray Cycles hits, with two baselines: the previous engine
    (global quantile edges + self-bias) and the single weighted-mean estimator (the scaling trap)."""
    hits, cnt = ds["hits"], ds["count"]; n = cnt.shape[0]
    zg = float(ds["ground_depth"])
    valid = np.arange(hits.shape[2])[None, None, :] < cnt[..., None]
    dep = hits[..., 0]; c = hits[..., 1]; t = hits[..., 2:5]
    tau = hit_tau(c, t) * valid[..., None]
    if not valid.any():
        return {"score": 1.0, "note": "no foliage over the footprint", "gate": "pass"}
    a, w, Bt = texel_bins(dep, valid, tau)
    # previous engine: global edges from depth quantiles
    e = bin_edges(dep[valid]); bias = min(0.25 * (e[4] - e[0]) / 4, 0.08); bi = bin_index(e, dep)
    Bg = np.stack([(tau * ((bi == k) & valid)[..., None]).sum(2) for k in range(4)], 2)
    tw = tau[..., 1].sum(2); zbar = (tau[..., 1] * dep).sum(2) / np.maximum(tw, 1e-9)
    def gt(z):
        m = (dep < np.asarray(z)[..., None]) & valid
        return np.exp(-(tau * m[..., None]).sum(2))
    covered = cnt > 0
    zG = np.full((n, n), zg)
    T_t = np.exp(-(Bt * texel_cov(a, w, zG)[..., None]).sum(2))
    T_g = np.exp(-(Bg * bin_cov(e, zG - bias)[..., None]).sum(2))
    T_n = np.where((zG > zbar)[..., None], np.exp(-tau.sum(2)), 1.0)
    G = gt(zG)
    eg = np.abs(T_t - G)[covered].max(-1); egg = np.abs(T_g - G)[covered].max(-1); en = np.abs(T_n - G)[covered].max(-1)
    # leaf receivers: 1 cm toward the light from every hit (the engine offsets receivers 0.6-2 cm), 20000 samples
    rng = np.random.default_rng(0)
    iy, ix, ih = np.nonzero(valid)
    pick = rng.choice(len(iy), min(20000, len(iy)), replace=False)
    iy, ix, ih = iy[pick], ix[pick], ih[pick]
    zr = dep[iy, ix, ih] - 0.01
    m_front = (dep[iy, ix] < zr[:, None]) & valid[iy, ix]
    T_gt = np.exp(-(tau[iy, ix] * m_front[..., None]).sum(1))
    Te = np.exp(-(Bt[iy, ix] * texel_cov(a[iy, ix], w[iy, ix], zr)[..., None]).sum(1))
    Tg = np.exp(-(Bg[iy, ix] * bin_cov(e, zr - bias)[..., None]).sum(1))
    Tn = np.where((zr > zbar[iy, ix])[:, None], np.exp(-tau[iy, ix].sum(1)), 1.0)
    err = lambda T: np.abs(T - T_gt).max(-1)
    es, esg, ens, e1 = err(Te), err(Tg), err(Tn), err(np.ones_like(T_gt))
    med, p95 = float(np.median(eg)), float(np.percentile(eg, 95))
    mae4, maeg, maen, mae1 = float(es.mean()), float(esg.mean()), float(ens.mean()), float(e1.mean())
    gate = "pass" if (med <= 0.02 and p95 <= 0.05 and mae4 < maen) else "fail"
    out = {"estimator": "per-texel 4 bins (engine), texel = deep_shadow grid cell", "grid": n,
           "rays_with_foliage": int(covered.sum()), "mean_hits": float(cnt[covered].mean()),
           "global_edges_m": e.round(3).tolist(),
           "ground": {"fourbin_median": med, "fourbin_p95": p95, "global_median": float(np.median(egg)), "global_p95": float(np.percentile(egg, 95)),
                      "naive_median": float(np.median(en)), "naive_p95": float(np.percentile(en, 95))},
           "self": {"fourbin_mae": mae4, "global_mae": maeg, "naive_mae": maen, "unshadowed_mae": mae1, "receivers": int(len(es)),
                    "fourbin_p95": float(np.percentile(es, 95)), "naive_p95": float(np.percentile(ens, 95))},
           "gate": gate, "rule": "ground receivers: median <= 0.02 and p95 <= 0.05 (max over RGB of |T_4bin - T_sorted|); "
                                 "leaf receivers: 4-bin mean error below the single weighted-mean estimator's"}
    # Cycles' own shadow (shadow_gt / shadow_ref) against the declared-transmission ground truth: does the path-traced
    # material transmit what the runtime tint says?
    try:
        g = load(stats["dir"] / "shadow_gt.png"); r = load(stats["dir"] / "shadow_ref.png")
        Tc = luma(lin(g)) / np.maximum(luma(lin(r)), 1e-4)
        Tc = np.asarray(Image.fromarray(np.clip(Tc * 255, 0, 255).astype(np.uint8)).resize((n, n), Image.BOX), np.float32) / 255
        Tc = Tc[::-1]                                   # image rows run top (max y) to bottom; deep grid rows run min y -> max y
        d = (Tc - luma(G))[covered]
        out["cycles_vs_declared"] = {"median_abs": float(np.median(np.abs(d))), "mean_signed": float(d.mean()),
                                     "note": "Cycles transmittance (shadow_gt/shadow_ref) minus product of declared per-material tints; "
                                             "positive = path-traced leaf passes more light than the runtime assumes"}
    except Exception as ex:
        out["cycles_vs_declared"] = {"error": repr(ex)[:120]}
    s = math.exp(-max(med - 0.02, 0) / 0.02) * math.exp(-max(p95 - 0.05, 0) / 0.05)
    s = 0.4 * s + 0.6 * math.exp(-mae4 / 0.12)
    out["score"] = round(float(s), 4)
    out["fourbin_beats_naive"] = mae4 < maen
    return out


def fixtures():
    """Unit fixtures for the 4-bin estimator (same functions the experiments use)."""
    res = {}
    e = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    B0 = np.zeros((4, 3))
    res["zero_foliage"] = bool(np.allclose(np.exp(-(B0 * bin_cov(e, 7.0)[:, None]).sum(0)), 1.0))
    B = np.zeros((4, 3)); B[2] = 0.7                                  # only bin 2 holds foliage
    res["empty_front_bins"] = bool(np.allclose(np.exp(-(B * bin_cov(e, 3.9)[:, None]).sum(0)), 1.0))
    zs = np.linspace(0, 9, 200); B = np.abs(np.random.default_rng(1).normal(size=(4, 3)))
    T = np.array([np.exp(-(B * bin_cov(e, z)[:, None]).sum(0)) for z in zs])
    res["monotonic_in_depth"] = bool((np.diff(T, axis=0) <= 1e-12).all())
    T2 = np.array([np.exp(-(2 * B * bin_cov(e, z)[:, None]).sum(0)) for z in zs])
    res["density_doubling_squares_T"] = bool(np.allclose(T2, T ** 2))
    # splat subdivision: one Gaussian vs two halves at mu +- small offset carry the same total tau per bin (CDF deposit)
    phi = lambda x: 0.5 * (1 + np.tanh(0.7978846 * (x + 0.044715 * x ** 3)))
    def dep(mu, sz, tau):
        c = np.array([phi((e[1] - mu) / sz), phi((e[2] - mu) / sz), phi((e[3] - mu) / sz), 1.0])
        return tau * np.array([c[0], c[1] - c[0], c[2] - c[1], 1 - c[2]])
    one = dep(3.0, 0.5, 1.0); two = dep(3.0, 0.5, 0.5) + dep(3.0, 0.5, 0.5)
    res["splat_subdivision_invariant"] = bool(np.allclose(one, two))
    res["splat_mass_conserved"] = bool(abs(one.sum() - 1.0) < 1e-9)
    # documented limitation: two layers inside one bin, receiver between them -> 4-bin assumes uniform density
    B = np.zeros((4, 3)); B[1] = 2.0                                  # true layers at 2.1 m and 3.9 m, 1.0 tau each
    t_est = float(np.exp(-(B * bin_cov(e, 3.0)[:, None]).sum(0))[0]); t_true = float(np.exp(-1.0))
    res["intra_bin_counterexample"] = {"receiver_m": 3.0, "true_T": round(t_true, 4), "fourbin_T": round(t_est, 4),
                                       "note": "equal here by symmetry; move the receiver to 2.2 m and the error is the known intra-bin limit",
                                       "at_2p2": {"true_T": round(float(np.exp(-1.0)), 4), "fourbin_T": round(float(np.exp(-2.0 * 0.1)), 4)}}
    # weighted-mean failure: two layers far apart; receiver between them; naive mean depth lies between and says lit/unlit wrongly
    z = np.array([1.0, 7.0]); tl = np.array([1.5, 1.5]); zbar = (z * tl).sum() / tl.sum()      # 4.0
    rec = 3.0; true = math.exp(-1.5); naive = 1.0 if rec < zbar else math.exp(-3.0)
    B = np.zeros((4, 3)); B[0] = 1.5; B[3] = 1.5
    four = float(np.exp(-(B * bin_cov(e, rec)[:, None]).sum(0))[0])
    res["weighted_mean_failure"] = {"receiver_m": rec, "true_T": round(true, 4), "naive_T": round(naive, 4), "fourbin_T": round(four, 4),
                                    "naive_wrong": abs(naive - true) > 0.5, "fourbin_right": abs(four - true) < 1e-6}
    # per-texel bins: the top leaf of a texel has nothing in front (T = 1); the leaf below sees exactly the first
    dep = np.array([[0.30, 0.42, 0.0]]); val = np.array([[True, True, False]]); tl = np.zeros((1, 3, 3)); tl[0, :2] = 1.5
    a_, w_, B_ = texel_bins(dep, val, tl)
    T_top = float(np.exp(-(B_[0] * texel_cov(a_[0:1], w_[0:1], np.array([0.29]))[0][:, None]).sum(0))[1])
    T_second = float(np.exp(-(B_[0] * texel_cov(a_[0:1], w_[0:1], np.array([0.41]))[0][:, None]).sum(0))[1])
    res["texel_top_leaf_unshadowed"] = bool(abs(T_top - 1) < 1e-9)
    res["known_limits"] = {"own_leaf_in_thin_last_bin": {"T": round(T_second, 4), "true": round(math.exp(-1.5), 4),
        "note": "a receiver 1 cm above its own leaf, in a texel whose last bin is 3 cm wide, counts half that leaf: the "
                "uniform-density assumption inside a bin; measured cost on real specimens is the 'self' error in each judge.json"}}
    res["all_pass"] = all(v is True for k, v in res.items() if isinstance(v, bool)) and res["weighted_mean_failure"]["fourbin_right"]
    return res


# ------------------------------------------------------------------------------------------------ anti-cheat code scan
CHEAT_PATTERNS = [
    # a texture coordinate offset by a periodic function of time (2D sway); Vogel/PCSS taps (uv + cos/sin of a fixed
    # angle) are not time-driven and do not match
    ("uv_warp", re.compile(r"\b(uv|texcoord|tc)\w*\s*[+\-]?=?\s*[^;\n]*\b(sin|cos)\s*\([^;\n]*\b(time|u\.res\.z|uTime|iTime|clock)\b")),
    ("perlin_smoke", re.compile(r"\b(perlin|fbm|snoise|simplex3?d?|curlNoise)\s*\(", re.I)),
]


def scan_code():
    files = [ROOT / "web/botany_webgpu.js", *sorted((ROOT / "harness/stages").glob("botany_*.py"))]
    hits = []
    for f in files:
        if not f.exists(): continue
        for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            for name, rx in CHEAT_PATTERNS:
                if rx.search(line): hits.append({"file": str(f.relative_to(ROOT)), "line": i, "kind": name, "text": line.strip()[:120]})
    return {"files": [str(f.relative_to(ROOT)) for f in files if f.exists()], "hits": hits}


# ------------------------------------------------------------------------------------------------ per-experiment blocks
def silhouette_block(d):
    import cv2
    sil = load(d / "silhouette.png", "L"); mac = load(d / "macro.png"); sky = load(d / "skyline.png"); ssil = load(d / "skyline_silhouette.png", "L")
    out = {}
    m = sil > 0.5
    # micro detail: Laplacian energy inside the plant in the macro view, normalised by mean luminance
    gm = luma(mac); lap = cv2.Laplacian(gm, cv2.CV_32F, ksize=3)
    mm = gm > 0.02
    out["macro_hf"] = float((lap[mm] ** 2).mean() / max(gm[mm].mean() ** 2, 1e-6)) if mm.any() else 0.0
    # outline: perimeter / convex-hull perimeter (lacy leaves >> 1) and share of outline in straight runs >= 14 px
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    per = sum(cv2.arcLength(c, True) for c in cs)
    hull = sum(cv2.arcLength(cv2.convexHull(c), True) for c in cs if len(c) > 2)
    out["edge_complexity"] = float(per / max(hull, 1.0))
    straight = 0.0
    for c in cs:
        ap = cv2.approxPolyDP(c, 0.75, True).reshape(-1, 2)
        if len(ap) < 2: continue
        seg = np.linalg.norm(np.diff(np.r_[ap, ap[:1]], axis=0), axis=1)
        straight += seg[seg >= 14].sum()
    out["straight_edge_frac"] = float(straight / max(per, 1.0))
    out["coverage"] = float(m.mean())
    # halo vs bright sky: thin ring outside the matte against the sky further out, and colour fringe just inside it
    ms = ssil > 0.5
    if ms.any() and sky is not None:
        ring = dilate(ms, 2) & ~ms; far = dilate(ms, 14) & ~dilate(ms, 7)
        Ls = luma(sky)
        out["halo_ring_vs_sky"] = float(Ls[ring].mean() / max(Ls[far].mean(), 1e-4) - 1) if ring.any() and far.any() else 0.0
        inner = ms & ~erode(ms, 2)
        L = lab(sky[inner]) if inner.any() else np.zeros((1, 3))
        hue = np.degrees(np.arctan2(L[:, 2], L[:, 1])) % 360; C = np.hypot(L[:, 1], L[:, 2])
        out["magenta_fringe_frac"] = float(((hue > 290) | (hue < 20)).astype(float)[C > 12].sum() / max(len(C), 1))
    else:
        out["halo_ring_vs_sky"] = None; out["magenta_fringe_frac"] = None
    s_detail = 1 - math.exp(-out["macro_hf"] / 0.08)
    s_edge = min(1.0, max(0.0, (out["edge_complexity"] - 1.0) / 1.5))
    s_flat = math.exp(-max(out["straight_edge_frac"] - 0.15, 0) / 0.15)
    s_halo = math.exp(-abs(out["halo_ring_vs_sky"] or 0) / 0.04) * math.exp(-(out["magenta_fringe_frac"] or 0) / 0.05)
    out["score"] = round(0.3 * s_detail + 0.25 * s_edge + 0.2 * s_flat + 0.25 * s_halo, 4)
    out["parts"] = {"detail": round(s_detail, 3), "edge": round(s_edge, 3), "flat_cards": round(s_flat, 3), "halo": round(s_halo, 3)}
    return out, m


def optical_block(d, m, audit, wet):
    oc = load(d / "overcast.png"); hd = load(d / "headlight.png"); hdd = load(d / "headlight_dry.png")
    bl = load(d / "backlight.png"); dk = load(d / "dark.png"); cl = load(d / "classes.png")
    out = {}
    L = lab(oc); C = np.hypot(L[..., 1], L[..., 2]); hue = np.degrees(np.arctan2(L[..., 2], L[..., 1])) % 360
    green = (hue > 95) & (hue < 170)
    out["chroma_p99"] = float(np.percentile(C[m], 99)) if m.any() else 0.0
    out["neon_frac"] = float(((C > 55) & green)[m].mean()) if m.any() else 0.0
    # wet vs dry highlights under the grazing headlights (same rig, coat on/off)
    def top(img):
        v = luma(img)[m]; return float(np.percentile(v, 99.5)) if v.size else 0.0
    def med(img):
        v = luma(img)[m]; return float(np.median(v)) if v.size else 0.0
    out["wet_dry_highlight_ratio"] = top(hd) / max(top(hdd), 1e-4)
    lw, ld = luma(lin(hd))[m], luma(lin(hdd))[m]
    out["wet_gain"] = float(np.maximum(lw - ld, 0).mean() / max(ld.mean(), 1e-6)) if m.any() else 0.0
    out["wet_glint_px"] = float(((lw - ld) > 0.05).mean()) if m.any() else 0.0
    out["dry_plastic_ratio"] = top(hdd) / max(med(hdd), 1e-4)
    out["dark_emission"] = float(dk[m].max()) if m.any() else 0.0
    out["audit_emission"] = max([a["emission"] for a in audit if a.get("class")] or [0.0])
    out["noise_driven_mask"] = any(a.get("noise_driven_mask") for a in audit if a.get("class"))
    out["image_cutout"] = any(a.get("alpha_from_image") for a in audit if a.get("class"))
    fr = [a.get("transparent_texel_rgb") for a in audit if a.get("alpha_from_image") and a.get("transparent_texel_rgb")]
    out["cutout_key_rgb"] = fr[0] if fr else None
    # backlight: leaf pixels lit from behind -> hue of transmitted light
    leaf = m & (cl[..., 0] > 0.5) & (cl[..., 1] < 0.5) & (cl[..., 2] < 0.5)
    Lb = lab(bl); hb = np.degrees(np.arctan2(Lb[..., 2], Lb[..., 1])) % 360; Cb = np.hypot(Lb[..., 1], Lb[..., 2])
    lit = leaf & (Lb[..., 0] > np.percentile(Lb[..., 0][leaf], 75) if leaf.any() else leaf)
    out["backlit_hue_deg"] = float(np.median(hb[lit])) if lit.any() else None
    out["backlit_chroma"] = float(np.median(Cb[lit])) if lit.any() else None
    # moss: matte when dry (yellow class)
    moss = m & (cl[..., 0] > 0.5) & (cl[..., 1] > 0.5) & (cl[..., 2] < 0.5)
    out["moss_frac"] = float(moss.mean() / max(m.mean(), 1e-6))
    out["moss_dry_spec"] = (float(np.percentile(luma(hdd)[moss], 99)) / max(float(np.median(luma(hdd)[moss])), 1e-4)) if moss.sum() > 50 else None
    s_neon = math.exp(-out["neon_frac"] / 0.02)
    s_wet = min(1.0, out["wet_gain"] / 0.15) if wet > 0.2 else 1.0
    s_plastic = math.exp(-max(out["dry_plastic_ratio"] - 6.0, 0) / 6.0)
    s_bl = 1.0
    if out["backlit_hue_deg"] is not None:            # real backlit leaves: yellow-green, Lab hue ~95-125 deg, moderate chroma
        s_bl = math.exp(-max(abs(out["backlit_hue_deg"] - 110) - 15, 0) / 20) * math.exp(-max((out["backlit_chroma"] or 0) - 60, 0) / 20)
    s_moss = 1.0 if out["moss_dry_spec"] is None else math.exp(-max(out["moss_dry_spec"] - 4.0, 0) / 4.0)
    out["score"] = round(0.3 * s_neon + 0.2 * s_wet + 0.15 * s_plastic + 0.25 * s_bl + 0.1 * s_moss, 4)
    out["parts"] = {"neon": round(s_neon, 3), "wet": round(s_wet, 3), "plastic": round(s_plastic, 3), "backlit": round(s_bl, 3), "moss": round(s_moss, 3)}
    return out


def dynamics_block(modes, subject):
    rng = DYN_RANGE[SUBJECT_ARCH.get(subject, "fern")]
    sims = modes.get("simulated") or []
    if not sims: return {"score": 0.5, "note": "no Warp result", "gate": "unmeasured"}
    a = (modes.get("archetypes") or {}).get(sims[0])
    if a is None: return {"score": 0.5, "note": f"Warp archetype {sims[0]} has no fitted modes", "gate": "unmeasured"}
    L = a.get("length_m") or 1.0
    vals = {"archetype": sims[0], "f1_hz": a.get("f1_hz"), "zeta1": a.get("zeta1"), "fit_r2": a.get("fit_r2"),
            "sag_over_L": (a.get("gravity_wet_sag_m") or 0) / L, "gust_tip_over_L": (a.get("gust_6p5ms_tip_m") or 0) / L,
            "f1_spread_rods": None}
    pr = a.get("per_rod") or []
    if len(pr) > 1:
        f = np.array([r["f1_hz"] for r in pr]); vals["f1_spread_rods"] = float(f.std() / max(f.mean(), 1e-6))
    fails = []
    if not (rng["f1"][0] <= (vals["f1_hz"] or 0) <= rng["f1"][1]): fails.append("f1")
    if not (rng["zeta"][0] <= (vals["zeta1"] or 0) <= rng["zeta"][1]): fails.append("damping")
    if (vals["fit_r2"] or 0) < 0.6: fails.append("two-mode fit")
    adv = []
    if vals["sag_over_L"] > rng["sag"]: adv.append("wet sag")
    if vals["gust_tip_over_L"] > rng["gust"]: adv.append("gust tip")
    vals["fails"] = fails; vals["advisory"] = adv; vals["gate"] = "pass" if not fails else "fail"
    vals["rule"] = f"literature ranges (not measured on site): f1 {rng['f1']} Hz, zeta {rng['zeta']}, fit R^2 >= 0.6; advisory: sag/L <= {rng['sag']}, gust tip/L <= {rng['gust']}"
    vals["score"] = round(max(0.0, 1 - 0.25 * len(fails) - 0.1 * len(adv)), 4)
    return vals


def perf_block(d, sp, bench):
    rt = d / "runtime"
    by = sum(p.stat().st_size for p in rt.glob("*.bin")) if rt.exists() else 0
    meta = {}
    try: meta = json.loads((rt / "botany_meta.json").read_text())
    except Exception: pass
    tris = int(sp.get("runtime_triangles") or meta.get("n_tris") or 0); spl = int(sp.get("splats") or 0)
    shadow_vram = 2 * (1024 * 1024 * 4) + 3 * 2 * (1024 * 1024 * 8)      # depth32 + 3 rgba16f bins, two slots
    out = {"runtime_tris": tris, "splats": spl, "bundle_bytes": by, "gpu_bytes_est": by + shadow_vram + spl * (96 + 80),
           "budget": BUDGET, "frame_ms": None, "frame_note": "not measured (pass --bench from web/botany_probe.html)"}
    if bench and d.name in bench:
        out["frame_ms"] = bench[d.name].get("frame_ms"); out["frame_note"] = bench[d.name].get("note", "botany_probe on M4 Max")
    u = max(tris / BUDGET["tris"], spl / BUDGET["splats"], by / BUDGET["bytes"])
    s = 1.0 if u <= 1 else math.exp(-(u - 1))
    if out["frame_ms"]: s *= min(1.0, 16.67 / max(out["frame_ms"], 1e-3))
    out["budget_use"] = round(u, 3); out["score"] = round(s, 4)
    return out


def realism_block(d, m, refs, dino):
    oc = load(d / "overcast.png"); mac = load(d / "macro.png"); bl = load(d / "backlight.png")
    out = {"n_real": refs["n"], "reference_dirs": refs["dirs"], "plate_crop": refs.get("plate_crop")}
    if refs["n"] == 0:
        out["score"] = None; out["note"] = "no real photographs for this subject"; return out, None
    # exposure: a real photo's exposure is arbitrary, so the render is scaled (linear light) until the plant's median
    # luminance equals the real set's vegetation median; colour, contrast and texture are then compared
    pm = luma(lin(oc))[m]
    gain = refs.get("veg_lum_med", 0.18) / max(float(np.median(pm)) if pm.size else 0.18, 1e-4)
    gain = float(np.clip(gain, 0.25, 16.0)); out["exposure_gain"] = gain
    enc = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.clip(x, 0, 1), 1 / 2.4) - 0.055)
    oc = np.clip(enc(lin(oc) * gain), 0, 1); mac = np.clip(enc(lin(mac) * gain), 0, 1)
    crop = bbox_crop(oc, m); mcrop = bbox_crop(m.astype(np.float32)[..., None].repeat(3, -1), m)[..., 0] > 0.5
    # DINOv2: candidate (overcast crop + macro) against every real photo; normalised by the real-vs-real mean
    if "emb" in refs:
        # floor: the same crop with the plant painted out (stage colour), so the grey stage itself earns nothing;
        # ceiling: the real set's own mean similarity. normalised = (candidate - floor) / (ceiling - floor)
        empty = crop.copy(); bg = crop[~mcrop] if (~mcrop).any() else crop.reshape(-1, 3)
        empty[mcrop] = np.median(bg, axis=0)
        E = dino.embed([crop, mac, empty])
        cs = E @ refs["emb"].T
        rr = float(np.mean(refs["dino_rr"])); floor = float(cs[2].mean())
        norm = lambda x: float(np.clip((x - floor) / max(rr - floor, 1e-3), 0, 1))
        out["dino"] = {"overcast_mean": float(cs[0].mean()), "overcast_max": float(cs[0].max()), "macro_mean": float(cs[1].mean()),
                       "empty_stage_floor": floor, "real_vs_real_mean": rr,
                       "real_vs_real_5_95": [float(np.percentile(refs["dino_rr"], 5)), float(np.percentile(refs["dino_rr"], 95))],
                       "overcast_normalised": norm(cs[0].mean()), "macro_normalised": norm(cs[1].mean())}
        out["dino"]["normalised"] = 0.6 * out["dino"]["overcast_normalised"] + 0.4 * out["dino"]["macro_normalised"]
        best = int(np.argmax(cs[0]))
    else:
        out["dino"] = None; best = 0
    hf = fft_hf_ratio(crop); s_hf, r_hf = band_score(hf, refs["hf"], 0.15)
    out["fft_hf"] = {"value": hf, "real_5_95": r_hf, "score": s_hf}
    g = glint_frac(crop, mcrop); s_g, r_g = band_score(math.log10(g + 1e-4), [math.log10(x + 1e-4) for x in refs["glint"]], 0.3)
    out["wet_glint"] = {"value": g, "real_5_95": [10 ** x - 1e-4 for x in r_g] if r_g else None, "score": s_g}
    w = sliced_w(lab_sample(crop, mcrop, 4000), refs["lab"]); s_l, r_l = band_score(w, refs["lab_rr"], 2.0)
    s_l = 1.0 if w <= (np.percentile(refs["lab_rr"], 95) if refs["lab_rr"] else 0) else s_l
    out["lab_distance"] = {"value": w, "real_vs_real_5_95": r_l, "score": s_l}
    parts = [(0.55, out["dino"]["normalised"] if out["dino"] else None), (0.15, s_hf), (0.2, s_l), (0.1, s_g)]
    wsum = sum(wt for wt, v in parts if v is not None)
    out["score"] = round(sum(wt * v for wt, v in parts if v is not None) / max(wsum, 1e-9), 4)
    out["closest_real"] = refs["files"][best] if refs["files"] else None
    out["caveat"] = "renders sit on a grey stage, real photos in the wild: DINOv2 and colour statistics carry that background difference"
    return out, (crop, mac, bl, best)


def vs_real_sheet(d, eid, cand, refs, res):
    crop, mac, bl, best = cand
    order = [best] + [k for k in range(refs["n"]) if k != best]
    reals = [refs["imgs"][k] for k in order[:4]]
    pc = load(ROOT / refs["plate_crop"]) if refs.get("plate_crop") else None
    cols = 4; W = TILE * cols
    sheet = Image.new("RGB", (W, 2 * TILE + 60), (10, 10, 10)); dr = ImageDraw.Draw(sheet)
    top = [("CANDIDATE overcast", crop), ("CANDIDATE macro", mac), ("CANDIDATE backlight", bl), ("PLATE (our scene)", pc)]
    for i, (lab_, im) in enumerate(top):
        if im is None: continue
        sheet.paste(Image.fromarray((resize(im if lab_ != "PLATE (our scene)" else center_crop(im, 1.0), TILE) * 255).astype(np.uint8)), (i * TILE, 30))
        dr.text((i * TILE + 6, 34), lab_, fill=(255, 220, 120))
    for i, im in enumerate(reals):
        sheet.paste(Image.fromarray((resize(im, TILE) * 255).astype(np.uint8)), (i * TILE, 30 + TILE))
        f = Path(refs["files"][order[i]]).name
        dr.text((i * TILE + 6, 34 + TILE), f"REAL {f[:34]}", fill=(120, 230, 255))
    r = res.get("realism", {})
    dn = r.get("dino") or {}
    dr.text((8, 8), f"{eid}   realism {r.get('score')}   dino {dn.get('overcast_mean', 0):.3f} (real-real {dn.get('real_vs_real_mean', 0):.3f})   "
                    f"fft {r.get('fft_hf', {}).get('value', 0):.2f} real {r.get('fft_hf', {}).get('real_5_95')}   "
                    f"lab {r.get('lab_distance', {}).get('value', 0):.1f}", fill=(230, 230, 230))
    sheet.save(d / "vs_real.jpg", quality=88)


# ------------------------------------------------------------------------------------------------ main
WEIGHTS = {"realism": 0.30, "silhouette": 0.15, "optical": 0.15, "shadow": 0.12, "dynamics": 0.13, "performance": 0.15}
NEEDED = ["overcast.png", "porch.png", "headlight.png", "headlight_dry.png", "backlight.png", "macro.png", "skyline.png",
          "silhouette.png", "skyline_silhouette.png", "classes.png", "dark.png", "deep_shadow.npz", "scene_stats.json"]


def judge_one(d, refs_db, dino, code, bench):
    met = json.loads((d / "metrics.json").read_text())
    spec = json.loads((d / "job.json").read_text()) if (d / "job.json").exists() else met.get("spec", {})
    subject = spec.get("subject"); species = (spec.get("params") or {}).get("species")
    res = {"id": d.name, "family": met.get("family"), "subject": subject, "species": species, "generator": met.get("generator"),
           "params": met.get("params"), "design_name": spec.get("design_name"), "hypothesis": spec.get("hypothesis"),
           "representation": (spec.get("params") or {}).get("representation", "mesh"), "provenance": spec.get("provenance"),
           "rejects": [], "gates": {}}
    missing = [f for f in NEEDED if not (d / f).exists()]
    if missing:
        res["rejects"].append("missing renders: " + ", ".join(missing)); res["score"] = 0.0; return res
    stats = json.loads((d / "scene_stats.json").read_text()); audit = stats.get("materials", [])
    sp = json.loads((d / "work/specimen.json").read_text()) if (d / "work/specimen.json").exists() else {}
    modes = json.loads((d / "runtime/botany_modes.json").read_text()) if (d / "runtime/botany_modes.json").exists() else {}
    sil, m = silhouette_block(d); res["silhouette"] = sil
    res["optical"] = optical_block(d, m, audit, float((spec.get("params") or {}).get("wet", 0.6)))
    ds = dict(np.load(d / "deep_shadow.npz")); stats["dir"] = d
    res["shadow"] = shadow_block(ds, stats)
    res["dynamics"] = dynamics_block(modes, subject)
    res["performance"] = perf_block(d, sp, bench)
    refs = refs_db.get(subject, species)
    res["realism"], cand = realism_block(d, m, refs, dino)
    if cand is not None: vs_real_sheet(d, d.name, cand, refs, res)
    # web previews for the catalog (full render resolution, JPEG): the PNGs stay on the worker
    (d / "web").mkdir(exist_ok=True)
    for rig in ("overcast", "porch", "headlight", "headlight_dry", "backlight", "macro", "skyline", "silhouette", "classes", "shadow_gt"):
        if (d / f"{rig}.png").exists():
            Image.open(d / f"{rig}.png").convert("RGB").save(d / "web" / f"{rig}.jpg", quality=90)
    # gates and hard rejects
    o = res["optical"]
    if o["noise_driven_mask"]: res["rejects"].append("procedural noise drives a mask (Perlin/Voronoi alpha)")
    if o["audit_emission"] > 0 or o["dark_emission"] > 0.02: res["rejects"].append(f"emission (audit {o['audit_emission']}, dark max {o['dark_emission']:.3f})")
    if code["hits"]: res["rejects"].append(f"UV-warp / Perlin code: {code['hits'][0]['file']}:{code['hits'][0]['line']}")
    if m.mean() < 0.002: res["rejects"].append("plant covers < 0.2 % of the frame")
    res["gates"] = {"shadow_4bin": res["shadow"].get("gate"), "dynamics": res["dynamics"].get("gate"),
                    "budget": "pass" if res["performance"]["budget_use"] <= 1 else "fail",
                    "no_neon": "pass" if o["neon_frac"] < 0.02 else "fail",
                    "halo": "pass" if abs(sil.get("halo_ring_vs_sky") or 0) < 0.05 and (sil.get("magenta_fringe_frac") or 0) < 0.05 else "fail",
                    "cutout_cards": "card" if o["image_cutout"] else "geometry"}
    blocks = {k: (res[k].get("score") if isinstance(res.get(k), dict) else None) for k in WEIGHTS}
    wsum = sum(WEIGHTS[k] for k, v in blocks.items() if v is not None)
    res["blocks"] = blocks
    res["score"] = round(sum(WEIGHTS[k] * v for k, v in blocks.items() if v is not None) / max(wsum, 1e-9), 4)
    res["gate_fails"] = [k for k, v in res["gates"].items() if v == "fail"]
    return res


def top_sheets(exp_root, top, refs_db):
    k = 0
    for i in range(0, len(top), 4):
        rows = top[i:i + 4]
        sheet = Image.new("RGB", (TILE * 5, len(rows) * TILE + 30), (10, 10, 10)); dr = ImageDraw.Draw(sheet)
        dr.text((8, 8), "rank / candidate overcast, macro, backlight, skyline | REAL photo of the species", fill=(230, 230, 230))
        for r, e in enumerate(rows):
            d = exp_root / e["id"]; y = 30 + r * TILE
            for c, n in enumerate(["overcast", "macro", "backlight", "skyline"]):
                im = load(d / f"{n}.png")
                if im is not None: sheet.paste(Image.fromarray((resize(im, TILE) * 255).astype(np.uint8)), (c * TILE, y))
            ref = refs_db.get(e.get("subject"), e.get("species"))
            cr = e.get("realism", {}).get("closest_real")
            if cr and ref["n"]:
                idx = ref["files"].index(cr) if cr in ref["files"] else 0
                sheet.paste(Image.fromarray((resize(ref["imgs"][idx], TILE) * 255).astype(np.uint8)), (4 * TILE, y))
                dr.text((4 * TILE + 6, y + 4), "REAL " + Path(cr).name[:30], fill=(120, 230, 255))
            dr.text((6, y + 4), f"#{e['rank']} {e['id']}  {e['score']:.3f}", fill=(255, 220, 120))
        sheet.save(exp_root / f"top20_{k}.jpg", quality=86); k += 1
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("--ids"); ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--top", type=int, default=20); ap.add_argument("--bench")
    a = ap.parse_args()
    scene = (ROOT / a.scene) if not Path(a.scene).is_absolute() else Path(a.scene)
    exp_root = scene / "experiments"
    t0 = time.time()
    dino = Dino(not a.no_dino); refs_db = Refs(scene, dino); code = scan_code()
    bench = json.loads(Path(a.bench).read_text()) if a.bench else None
    fx = fixtures(); (exp_root / "fixtures.json").write_text(json.dumps(fx, indent=1))
    rows, others = [], []
    ids = set(a.ids.split(",")) if a.ids else None
    for d in sorted(p for p in exp_root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))):
        if ids and d.name not in ids: continue
        if not (d / "metrics.json").exists(): continue
        met = json.loads((d / "metrics.json").read_text())
        if met.get("status") != "ok":
            others.append({"id": d.name, "family": met.get("family"), "status": met.get("status"), "reason": met.get("reason") or met.get("result", {}).get("failed_stage"),
                           "alias_of": met.get("alias_of"), "design_name": (met.get("spec") or {}).get("design_name"), "subject": (met.get("spec") or {}).get("subject")})
            continue
        try:
            r = judge_one(d, refs_db, dino, code, bench)
        except Exception as ex:
            import traceback; traceback.print_exc()
            r = {"id": d.name, "family": met.get("family"), "rejects": [f"judge error: {ex!r}"[:200]], "score": 0.0}
        (d / "judge.json").write_text(json.dumps(r, indent=1, default=float))
        rows.append(r); print(f"{d.name:44s} {r.get('score', 0):.3f} {'REJECT ' + r['rejects'][0] if r.get('rejects') else ''}", flush=True)
    # rank: hard rejects last; then gate failures count; then score
    rows.sort(key=lambda r: (bool(r.get("rejects")), len(r.get("gate_fails") or []), -r.get("score", 0)))
    for i, r in enumerate(rows): r["rank"] = i + 1
    # top 20: score order, at most 4 per family, at least 2 per subject when available
    top, fam = [], {}
    for r in rows:
        if r.get("rejects"): continue
        if fam.get(r["family"], 0) >= 4: continue
        top.append(r); fam[r["family"]] = fam.get(r["family"], 0) + 1
        if len(top) >= a.top: break
    for s in sorted({r.get("subject") for r in rows if not r.get("rejects")}, key=str):
        while sum(1 for r in top if r.get("subject") == s) < 2:
            extra = next((r for r in rows if r.get("subject") == s and not r.get("rejects") and r not in top), None)
            if extra is None: break
            if len(top) >= a.top:      # drop the lowest-ranked entry of a subject that has more than two
                cnt = {}
                for r in top: cnt[r.get("subject")] = cnt.get(r.get("subject"), 0) + 1
                victim = next((r for r in reversed(top) if cnt[r.get("subject")] > 2), None)
                if victim is None: break
                top.remove(victim)
            top.append(extra)
    top.sort(key=lambda r: r["rank"])
    n_sheets = top_sheets(exp_root, top, refs_db) if top else 0
    slim = lambda r: {k: r.get(k) for k in ("id", "rank", "score", "family", "subject", "species", "generator", "representation", "params", "design_name",
                                            "hypothesis", "provenance", "blocks", "gates", "gate_fails", "rejects")} | {
        "realism": {k: (r.get("realism") or {}).get(k) for k in ("score", "exposure_gain", "dino", "fft_hf", "lab_distance", "wet_glint", "n_real", "closest_real", "plate_crop", "reference_dirs")},
        "shadow": {k: (r.get("shadow") or {}).get(k) for k in ("ground", "self", "global_edges_m", "cycles_vs_declared", "fourbin_beats_naive", "gate")},
        "dynamics": {k: (r.get("dynamics") or {}).get(k) for k in ("archetype", "f1_hz", "zeta1", "fit_r2", "sag_over_L", "gust_tip_over_L", "fails", "advisory", "note")},
        "performance": {k: (r.get("performance") or {}).get(k) for k in ("runtime_tris", "splats", "bundle_bytes", "budget_use", "frame_ms", "frame_note")},
        "silhouette": {k: (r.get("silhouette") or {}).get(k) for k in ("macro_hf", "edge_complexity", "straight_edge_frac", "halo_ring_vs_sky", "magenta_fringe_frac", "parts")},
        "optical": {k: (r.get("optical") or {}).get(k) for k in ("neon_frac", "chroma_p99", "wet_dry_highlight_ratio", "wet_gain", "dry_plastic_ratio", "backlit_hue_deg", "backlit_chroma", "image_cutout", "parts")}}
    refs_summary = {f"{s}|{sp}": {"n": v["n"], "dirs": v["dirs"], "files": v["files"], "plate_crop": v.get("plate_crop")}
                    for (s, sp), v in refs_db.cache.items()}
    lb = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "weights": WEIGHTS, "budget_per_plant": BUDGET,
          "dino": dino.ok, "code_scan": code, "fixtures": fx, "n_judged": len(rows), "n_other": len(others),
          "top": [r["id"] for r in top], "top_sheets": [f"top20_{k}.jpg" for k in range(n_sheets)],
          "rows": [slim(r) for r in rows], "not_run": others, "references": refs_summary, "reference_credits": refs_db.meta,
          "seconds": round(time.time() - t0, 1)}
    (exp_root / "leaderboard.json").write_text(json.dumps(lb, indent=1, default=float))
    print("RESULT", json.dumps({"judged": len(rows), "top": lb["top"][:5], "fixtures_pass": fx["all_pass"], "dino": dino.ok, "code_hits": len(code["hits"])}))


if __name__ == "__main__":
    main()
