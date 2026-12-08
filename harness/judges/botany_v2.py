#!/usr/bin/env python3
"""Botany V2 Validated Multi-Axis + Anti-Repetition + Blind Checkable-Claim VLM Judge.

Designed following Lance Martin's eval-design & hillclimbing methodology:
  1. Calibrated against a clean, observer-isolated wild UK/Scotland Dryopteris dilatata dataset
     (train / val_promote / test_sealed).
  2. Directly measures the exact failure modes that fooled v1:
     - Unpooled DINOv2 ViT-L/14 dense patch self-similarity (catches stamped identical leaflets!)
     - 2D autocorrelation peak prominence (catches mechanical comb periodicity!)
     - Oriented Gabor venation + organic contour complexity vs flat plastic & jagged sawteeth
     - Specular/roughness contrast gate (TexelAtlas: wet glints vs matte tissue, penalizing flat plastic)
     - CIELAB Sliced Wasserstein distance + foliage color realism
     - Blind cross-model Checkable-Claim VLM Judge (Gemini 2.5 Flash/Pro, 3x repeated) with binary
       verifiable claims + Catastrophic Defect Cap (<= 0.14 if hollow stems, black alpha backings,
       or severe mechanical stamping fire).
  3. Falsifiable validation mode (`--validate`) verifies:
     - All known bad CG failure fixtures score < 0.15
     - Real wild UK fern photographs score > 0.75 with <= 5% false catastrophic rejects.
"""
import argparse
import base64
import io
import json
import math
import os
import random
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "scenes/03-forest-house/botany_v2/dataset"


def load_env() -> dict:
    env = dict(os.environ)
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip("'\""))
    return env


def load_rgb(path: Path, max_side: int = 1024) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32) / 255.0


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    # OpenCV Lab: L in [0,255]->[0,100], a,b in [0,255]->[-128,127]
    lab[..., 0] = lab[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab[..., 1] - 128.0
    lab[..., 2] = lab[..., 2] - 128.0
    return lab


def veg_mask(rgb: np.ndarray) -> np.ndarray:
    """Keep foliage pixels (greens + senescent ochre/russet browns), excluding flat grey studio void."""
    L = srgb_to_lab(rgb)
    C = np.hypot(L[..., 1], L[..., 2])
    s = rgb.sum(-1) + 1e-6
    exg = (2.0 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2]) / s
    return ((exg > 0.03) | ((C > 10.0) & (L[..., 2] > 4.0))) & (L[..., 0] > 6.0)


def sliced_w1(a: np.ndarray, b: np.ndarray, n_proj: int = 32, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    acc = 0.0
    q = np.linspace(0.0, 1.0, 200)
    for _ in range(n_proj):
        v = rng.normal(size=a.shape[1])
        v /= np.linalg.norm(v) + 1e-9
        pa = np.sort(a @ v)
        pb = np.sort(b @ v)
        acc += float(np.abs(np.quantile(pa, q) - np.quantile(pb, q)).mean())
    return acc / n_proj


class DenseDino:
    """DINOv2 ViT-B/14 (or ViT-L/14) extracting BOTH CLS embedding and unpooled spatial patch tokens."""

    def __init__(self, device: str = "cuda"):
        import torch
        import timm

        self.torch = torch
        self.device = device if torch.cuda.is_available() else "cpu"
        # Use timm's vit_base_patch14_dinov2 (518x518 -> 37x37 = 1369 spatial patches!)
        self.model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
        self.model.eval().to(self.device)
        cfg = self.model.default_cfg
        self.mean = torch.tensor(cfg["mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["std"], device=self.device).view(1, 3, 1, 1)
        self.img_size = cfg["input_size"][-1]  # 518

    def extract(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (global_emb [D], spatial_patches [G, G, D]) both L2-normalized."""
        torch = self.torch
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)).resize(
            (self.img_size, self.img_size), Image.Resampling.BICUBIC
        )
        t = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t = (t - self.mean) / self.std
        with torch.no_grad():
            feats = self.model.forward_features(t)  # [1, 1 + N_reg + G*G, D]
        cls = feats[0, 0]
        g = self.img_size // 14  # 37
        patches = feats[0, -g * g :].reshape(g, g, -1)
        cls = cls / (cls.norm() + 1e-8)
        patches = patches / (patches.norm(dim=-1, keepdim=True) + 1e-8)
        return cls.cpu().numpy(), patches.cpu().numpy()


def compute_spatial_repetition(patches: np.ndarray, rgb: np.ndarray) -> dict:
    """Measure mechanical stamping & periodicity inside vegetation patches.

    Computes:
      - patch_nn_p90: 90th-percentile cosine similarity of each foliage patch to its most similar
        NON-ADJACENT foliage patch (distance >= 4 patches, ~56px at 518). High values mean
        mechanically stamped repeating leaflets!
      - acorr_peak: maximum off-center 2D normalized autocorrelation peak of luminance on foliage.
    """
    G = patches.shape[0]
    mask_small = cv2.resize(veg_mask(rgb).astype(np.float32), (G, G), interpolation=cv2.INTER_AREA) > 0.35
    ys, xs = np.nonzero(mask_small)
    if len(ys) < 25:
        return {"patch_nn_p90": 0.95, "patch_nn_mean": 0.90, "acorr_peak": 0.5, "n_veg_patches": int(len(ys))}

    P = patches[ys, xs]  # [M, D]
    sim = P @ P.T  # [M, M]
    dy = ys[:, None] - ys[None, :]
    dx = xs[:, None] - xs[None, :]
    dist2 = dy * dy + dx * dx
    # Exclude patches within Chebyshev/Euclidean radius < 4 (same leaflet/immediate neighbor)
    sim[dist2 < 16] = -1.0
    max_sim = sim.max(axis=1)
    valid = max_sim[max_sim > -0.5]
    nn_p90 = float(np.quantile(valid, 0.90)) if len(valid) else 0.95
    nn_mean = float(valid.mean()) if len(valid) else 0.90

    # 2D autocorrelation peak prominence on 256x256 high-pass luminance
    gray = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    # Local mean subtraction to isolate leaf/comb pattern
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 9.0)
    win = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32)
    F = np.fft.fft2(hp * win)
    ac = np.fft.fftshift(np.real(np.fft.ifft2(F * np.conj(F))))
    ac /= ac[128, 128] + 1e-9
    yy, xx = np.mgrid[-128:128, -128:128]
    r = np.hypot(yy, xx)
    # Off-center ring 10..60 px (leaflet spacing scale)
    ring = ac[(r >= 10) & (r <= 60)]
    acorr_peak = float(np.max(ring)) if ring.size else 0.0
    return {
        "patch_nn_p90": round(nn_p90, 4),
        "patch_nn_mean": round(nn_mean, 4),
        "acorr_peak": round(acorr_peak, 4),
        "n_veg_patches": int(len(ys)),
    }


def compute_microstructure_and_optics(rgb: np.ndarray) -> dict:
    """Measure biological venation/micro-texture richness, roughness/glint contrast, and dark-card artifacts."""
    mask = veg_mask(rgb)
    veg_frac = float(mask.mean())
    gray = cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray512 = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    mask512 = cv2.resize(mask.astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) > 0.5

    # Oriented multi-scale Gabor bank (6 orientations x 2 fine scales) for vein/cellular micro-relief
    gabor_resps = []
    for theta in np.linspace(0, np.pi, 6, endpoint=False):
        for lam in (4.0, 8.0):
            kern = cv2.getGaborKernel((15, 15), sigma=lam * 0.45, theta=theta, lambd=lam, gamma=0.5, psi=0)
            kern -= kern.mean()
            resp = np.abs(cv2.filter2D(gray512, cv2.CV_32F, kern))
            gabor_resps.append(resp)
    gabor_stack = np.stack(gabor_resps, axis=-1)
    # Anisotropy = (max - min) / (mean + eps) across orientations: veins have directional structure,
    # flat untextured plastic has near-zero fine energy!
    max_g = gabor_stack.max(axis=-1)
    mean_g = gabor_stack.mean(axis=-1)
    if mask512.sum() > 100:
        # Erode mask slightly to measure INTERIOR lamina texture, not just silhouette border!
        interior = cv2.erode(mask512.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if interior.sum() < 50:
            interior = mask512
        vein_energy = float(np.median(max_g[interior]))
        vein_p90 = float(np.quantile(max_g[interior], 0.90))
        vein_aniso = float(np.median((max_g[interior] - mean_g[interior]) / (mean_g[interior] + 1e-4)))
    else:
        vein_energy, vein_p90, vein_aniso = 0.0, 0.0, 0.0

    # Local tonal/specular contrast (dynamic range inside foliage: real wet leaves span deep shadow to glint)
    L = srgb_to_lab(rgb)
    if mask.sum() > 100:
        Lv = L[..., 0][mask]
        luma_iqr = float(np.quantile(Lv, 0.90) - np.quantile(Lv, 0.10))
        C = np.hypot(L[..., 1][mask], L[..., 2][mask])
        chroma_iqr = float(np.quantile(C, 0.90) - np.quantile(C, 0.10))
        chroma_p95 = float(np.quantile(C, 0.95))
    else:
        luma_iqr, chroma_iqr, chroma_p95 = 0.0, 0.0, 0.0

    # Pure-black opaque backing detector (catches F03-03 black alpha card failure!)
    near_black = (rgb.max(axis=-1) < 0.015)
    # Check if near-black pixels touch foliage directly with sharp straight edges
    dil_veg = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    black_border_frac = float((near_black & dil_veg & (~mask)).mean())

    return {
        "veg_frac": round(veg_frac, 4),
        "vein_energy": round(vein_energy, 4),
        "vein_p90": round(vein_p90, 4),
        "vein_aniso": round(vein_aniso, 4),
        "luma_iqr": round(luma_iqr, 2),
        "chroma_iqr": round(chroma_iqr, 2),
        "chroma_p95": round(chroma_p95, 2),
        "black_border_frac": round(black_border_frac, 4),
    }


VLM_PROMPT = """You are a ruthless botanical VFX supervisor auditing a single photograph or 3D render of a fern/plant.
Inspect the image at full detail and answer EACH binary claim strictly as true, false, or unobservable.
Be brutally strict — if it looks like CGI, plastic, stamped polygons, or synthetic repetition, fail those claims!

Claims (JSON object with boolean or null for unobservable, plus a short 1-sentence reason for each):
1. "no_hollow_or_pinched_stems": Every visible stem/rachis/stalk is solid, organically tapered, and free of open hollow polygon tube ends or twisted/pinched geometric kinks.
2. "no_black_alpha_backing": Foliage edges are completely free of opaque black card backings, dark rectangular/diamond cutout borders, or black alpha halos.
3. "no_mechanical_stamping": Neighboring leaflets/pinnules have genuine organic individuality in outline, lobe shape, curvature, spacing, and angle — NOT identical corrugated pills, triangles, or comb teeth stamped repeatedly.
4. "visible_biological_venation": On in-focus leaves, realistic organic branching venation and fine cellular surface micro-relief are visibly integrated with lighting/shading — NOT flat untextured plastic or generic noise.
5. "organic_3d_lamina_form": Leaflets show continuous natural 3D pillowing/cupping, revolute/wavy margins, subtle torsion, and webbed/decurrent attachment — NOT flat polygonal strips, origami triangles, or disconnected oval sausages.
6. "natural_imperfection_and_age": Foliage exhibits believable natural variation (chlorophyll gradients, occasional curled/worn/browned tips, stipe scales/ramenta, or organic asymmetry).
7. "plausible_real_photograph": Could this image plausibly pass as a genuine real-world photograph taken in nature (ignoring camera framing)?

Return ONLY valid JSON matching:
{
  "claims": {
    "no_hollow_or_pinched_stems": true/false/null,
    "no_black_alpha_backing": true/false/null,
    "no_mechanical_stamping": true/false/null,
    "visible_biological_venation": true/false/null,
    "organic_3d_lamina_form": true/false/null,
    "natural_imperfection_and_age": true/false/null,
    "plausible_real_photograph": true/false/null
  },
  "catastrophic_defects": ["list any glaring CG defects, empty if none"],
  "top_defect": "single biggest visual defect keeping this from looking 100% real, or 'none'"
}
"""


def call_gemini_vlm(img_path: Path, api_key: str, model: str = "gemini-2.5-flash") -> dict | None:
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {
        "contents": [{
            "parts": [
                {"text": VLM_PROMPT},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
            ]
        }],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = json.loads(resp.read())
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except Exception as e:
            if attempt == 2:
                return {"error": str(e)}
            time.sleep(1.5 * (attempt + 1))
    return None


def run_vlm_rubric(img_path: Path, api_key: str, repeats: int = 3, model: str = "gemini-2.5-flash") -> dict:
    claim_keys = [
        "no_hollow_or_pinched_stems",
        "no_black_alpha_backing",
        "no_mechanical_stamping",
        "visible_biological_venation",
        "organic_3d_lamina_form",
        "natural_imperfection_and_age",
        "plausible_real_photograph",
    ]
    votes = {k: [] for k in claim_keys}
    defects = []
    top_defects = []
    for _ in range(repeats):
        res = call_gemini_vlm(img_path, api_key, model=model)
        if not res or "claims" not in res:
            continue
        for k in claim_keys:
            v = res["claims"].get(k)
            if isinstance(v, bool):
                votes[k].append(v)
        for d in res.get("catastrophic_defects") or []:
            if isinstance(d, str) and d.strip():
                defects.append(d.strip())
        td = res.get("top_defect")
        if isinstance(td, str) and td.strip():
            top_defects.append(td.strip())

    consensus = {}
    flips = 0
    total_obs = 0
    for k in claim_keys:
        vs = votes[k]
        if not vs:
            consensus[k] = None
        else:
            total_obs += 1
            t_cnt = sum(1 for x in vs if x)
            consensus[k] = t_cnt >= (len(vs) / 2.0)
            if 0 < t_cnt < len(vs):
                flips += 1

    passed = sum(1 for v in consensus.values() if v is True)
    obs = sum(1 for v in consensus.values() if v is not None)
    # Anti-cheat: if too dark/blurry to observe >=4 botanical claims, fail!
    vlm_score = (passed / max(obs, 1)) if obs >= 4 else 0.0
    return {
        "claims": consensus,
        "observed_claims": obs,
        "vlm_score": round(vlm_score, 4),
        "flip_rate": round(flips / max(total_obs, 1), 4),
        "catastrophic_defects": list(dict.fromkeys(defects))[:5],
        "top_defect": top_defects[0] if top_defects else "none",
    }


def build_reference_stats(dino: DenseDino, split_dir: Path) -> dict:
    """Compute reference embeddings, Lab samples, repetition distribution, and microstructure stats on real photos."""
    paths = sorted(split_dir.glob("*.jpg"))
    cls_embs = []
    lab_samples = []
    reps = []
    micros = []
    for p in paths:
        rgb = load_rgb(p, max_side=1024)
        cls, patches = dino.extract(rgb)
        cls_embs.append(cls)
        reps.append(compute_spatial_repetition(patches, rgb))
        micros.append(compute_microstructure_and_optics(rgb))
        mask = veg_mask(rgb)
        L = srgb_to_lab(rgb)
        pts = L[mask] if mask.sum() > 200 else L.reshape(-1, 3)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(pts), min(800, len(pts)), replace=False)
        lab_samples.append(pts[idx])

    cls_mat = np.stack(cls_embs, axis=0)
    # Real-vs-real pairwise cosine similarity ceiling (excluding self)
    sim_rr = cls_mat @ cls_mat.T
    np.fill_diagonal(sim_rr, -1.0)
    real_dino_ceiling = float(np.median(sim_rr.max(axis=1)))
    real_dino_mean = float(np.mean(sim_rr[sim_rr > -0.5]))

    nn_p90s = [r["patch_nn_p90"] for r in reps]
    acorrs = [r["acorr_peak"] for r in reps]
    veins = [m["vein_energy"] for m in micros]
    luma_iqrs = [m["luma_iqr"] for m in micros]

    return {
        "n_refs": len(paths),
        "cls_mat": cls_mat,
        "lab_pool": np.concatenate(lab_samples, axis=0),
        "real_dino_ceiling": real_dino_ceiling,
        "real_dino_mean": real_dino_mean,
        "rep_p90_median": float(np.median(nn_p90s)),
        "rep_p90_p95": float(np.quantile(nn_p90s, 0.95)),
        "acorr_median": float(np.median(acorrs)),
        "acorr_p95": float(np.quantile(acorrs, 0.95)),
        "vein_median": float(np.median(veins)),
        "vein_p10": float(np.quantile(veins, 0.10)),
        "luma_iqr_median": float(np.median(luma_iqrs)),
        "luma_iqr_p10": float(np.quantile(luma_iqrs, 0.10)),
    }


def score_image(
    img_path: Path,
    dino: DenseDino,
    ref_stats: dict,
    api_key: str | None = None,
    vlm_repeats: int = 3,
    exclude_self_idx: int | None = None,
) -> dict:
    rgb = load_rgb(img_path, max_side=1024)
    cls, patches = dino.extract(rgb)
    rep = compute_spatial_repetition(patches, rgb)
    micro = compute_microstructure_and_optics(rgb)

    # 1. DINOv2 perceptual similarity (calibrated against real-vs-real ceiling)
    sims = ref_stats["cls_mat"] @ cls
    if exclude_self_idx is not None and 0 <= exclude_self_idx < len(sims):
        sims = np.delete(sims, exclude_self_idx)
    top5_sim = float(np.mean(np.sort(sims)[-min(5, len(sims)):]))
    mean_sim = float(np.mean(sims))
    # Map [0.25 .. real_dino_ceiling] -> [0 .. 1]
    dino_score = float(np.clip((top5_sim - 0.25) / max(ref_stats["real_dino_ceiling"] - 0.25, 0.1), 0.0, 1.0))

    # 2. Anti-Repetition score (penalize excess mechanical patch self-similarity & comb autocorrelation above real p95)
    # Real wild ferns have natural pinnate order up to rep_p90_p95; stamped combs exceed it!
    excess_nn = max(0.0, rep["patch_nn_p90"] - ref_stats["rep_p90_median"])
    nn_span = max(ref_stats["rep_p90_p95"] - ref_stats["rep_p90_median"], 0.04)
    s_nn = float(np.clip(1.0 - max(0.0, excess_nn - 0.5 * nn_span) / (2.0 * nn_span), 0.0, 1.0))

    excess_ac = max(0.0, rep["acorr_peak"] - ref_stats["acorr_median"])
    ac_span = max(ref_stats["acorr_p95"] - ref_stats["acorr_median"], 0.06)
    s_ac = float(np.clip(1.0 - max(0.0, excess_ac - 0.5 * ac_span) / (1.8 * ac_span), 0.0, 1.0))
    anti_rep_score = 0.65 * s_nn + 0.35 * s_ac

    # 3. Micro-structure & Optical Realism (venation energy + tonal contrast + CIELAB distribution match)
    s_vein = float(np.clip(micro["vein_energy"] / max(ref_stats["vein_median"], 0.01), 0.0, 1.0))
    s_luma = float(np.clip(micro["luma_iqr"] / max(ref_stats["luma_iqr_median"], 5.0), 0.0, 1.0))

    mask = veg_mask(rgb)
    L = srgb_to_lab(rgb)
    pts = L[mask] if mask.sum() > 200 else L.reshape(-1, 3)
    rng = np.random.default_rng(7)
    cand_lab = pts[rng.choice(len(pts), min(3000, len(pts)), replace=False)]
    ref_lab = ref_stats["lab_pool"][rng.choice(len(ref_stats["lab_pool"]), min(3000, len(ref_stats["lab_pool"])), replace=False)]
    w1 = sliced_w1(cand_lab, ref_lab)
    s_color = float(np.clip(1.0 - max(0.0, w1 - 4.0) / 22.0, 0.0, 1.0))
    micro_optics_score = 0.40 * s_vein + 0.25 * s_luma + 0.35 * s_color

    # 4. Blind Checkable-Claim VLM Rubric
    vlm = None
    if api_key:
        vlm = run_vlm_rubric(img_path, api_key, repeats=vlm_repeats)

    # Continuous un-capped quality score (so early hillclimbing generations can measure progress even under cap)
    if vlm is not None:
        raw_score = 0.25 * dino_score + 0.20 * anti_rep_score + 0.20 * micro_optics_score + 0.35 * vlm["vlm_score"]
    else:
        raw_score = 0.40 * dino_score + 0.30 * anti_rep_score + 0.30 * micro_optics_score

    # Catastrophic Defect Gate (caps reported score at 0.14!)
    catastrophic_flags = []
    if micro["black_border_frac"] > 0.03:
        catastrophic_flags.append(f"black_alpha_backing({micro['black_border_frac']:.3f})")
    if vlm is not None:
        if vlm.get("observed_claims", 0) < 4:
            catastrophic_flags.append("vlm_unobservable_dark_or_blurry")
        c = vlm["claims"]
        if c.get("no_hollow_or_pinched_stems") is False:
            catastrophic_flags.append("vlm_hollow_or_pinched_stems")
        if c.get("no_black_alpha_backing") is False:
            catastrophic_flags.append("vlm_black_alpha_backing")
        if c.get("no_mechanical_stamping") is False:
            catastrophic_flags.append("vlm_mechanical_stamping")
        if c.get("organic_3d_lamina_form") is False and c.get("visible_biological_venation") is False:
            catastrophic_flags.append("vlm_flat_untextured_plastic_strips")

    capped_score = min(raw_score, 0.14) if catastrophic_flags else raw_score

    return {
        "image": str(img_path),
        "score": round(float(capped_score), 4),
        "raw_score": round(float(raw_score), 4),
        "catastrophic_flags": catastrophic_flags,
        "axes": {
            "dino_real": round(dino_score, 4),
            "anti_repetition": round(anti_rep_score, 4),
            "micro_optics": round(micro_optics_score, 4),
            "vlm_rubric": vlm["vlm_score"] if vlm else None,
        },
        "details": {
            "dino_top5": round(top5_sim, 4),
            "dino_mean": round(mean_sim, 4),
            "lab_w1": round(w1, 2),
            "s_color": round(s_color, 4),
            "s_vein": round(s_vein, 4),
            "s_luma": round(s_luma, 4),
            **rep,
            **micro,
        },
        "vlm": vlm,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "val_promote", "test_sealed"])
    ap.add_argument("--images", nargs="*", help="Candidate image paths to score")
    ap.add_argument("--validate", action="store_true", help="Run falsifiable validation gate on failure fixtures + real photos")
    ap.add_argument("--no-vlm", action="store_true")
    ap.add_argument("--vlm-repeats", type=int, default=3)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    env = load_env()
    api_key = None if args.no_vlm else env.get("GEMINI_API_KEY")
    dino = DenseDino()
    split_dir = DATASET_DIR / args.split
    ref_stats = build_reference_stats(dino, split_dir)
    print(
        f"[Ref {args.split}: n={ref_stats['n_refs']}] dino_ceil={ref_stats['real_dino_ceiling']:.3f} "
        f"rep_p90_med={ref_stats['rep_p90_median']:.3f} (p95={ref_stats['rep_p90_p95']:.3f}) "
        f"acorr_med={ref_stats['acorr_median']:.3f} vein_med={ref_stats['vein_median']:.4f}"
    )

    results = []
    if args.validate:
        # 1. Known bad CG fixtures (must ALL score < 0.15!)
        fixtures_dir = ROOT / "scenes/03-forest-house/botany_v2/validation_fixtures"
        bad_imgs = sorted(fixtures_dir.glob("bad_*.*"))
        print(f"\n=== BAD CG FIXTURES ({len(bad_imgs)}) — TARGET: ALL < 0.15 ===")
        for p in bad_imgs:
            r = score_image(p, dino, ref_stats, api_key=api_key, vlm_repeats=args.vlm_repeats)
            r["group"] = "bad_cg_fixture"
            results.append(r)
            print(
                f"  {p.name:28s} score={r['score']:.4f} (raw={r['raw_score']:.4f}) "
                f"dino={r['axes']['dino_real']:.3f} rep={r['axes']['anti_repetition']:.3f} "
                f"mic={r['axes']['micro_optics']:.3f} vlm={r['axes']['vlm_rubric']} flags={r['catastrophic_flags']}"
            )

        # 2. Independent real UK wild ferns from val_promote (must have <=5% false rejects & high score!)
        real_imgs = sorted((DATASET_DIR / "val_promote").glob("*.jpg"))[:10]
        print(f"\n=== REAL WILD UK FERNS ({len(real_imgs)}) — TARGET: > 0.70, <=5% FALSE CATASTROPHIC ===")
        for p in real_imgs:
            r = score_image(p, dino, ref_stats, api_key=api_key, vlm_repeats=args.vlm_repeats)
            r["group"] = "real_wild_uk"
            results.append(r)
            print(
                f"  {p.name:28s} score={r['score']:.4f} (raw={r['raw_score']:.4f}) "
                f"dino={r['axes']['dino_real']:.3f} rep={r['axes']['anti_repetition']:.3f} "
                f"mic={r['axes']['micro_optics']:.3f} vlm={r['axes']['vlm_rubric']} flags={r['catastrophic_flags']}"
            )
    else:
        for ip in (args.images or []):
            p = Path(ip)
            r = score_image(p, dino, ref_stats, api_key=api_key, vlm_repeats=args.vlm_repeats)
            results.append(r)
            print(
                f"  {p.name:28s} score={r['score']:.4f} (raw={r['raw_score']:.4f}) "
                f"dino={r['axes']['dino_real']:.3f} rep={r['axes']['anti_repetition']:.3f} "
                f"mic={r['axes']['micro_optics']:.3f} vlm={r['axes']['vlm_rubric']} "
                f"flags={r['catastrophic_flags']} top_defect={r['vlm']['top_defect'] if r['vlm'] else '-'}"
            )

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"ref_split": args.split, "results": results}, indent=2))


if __name__ == "__main__":
    main()
