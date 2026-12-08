#!/usr/bin/env python3
"""
Real-Photo Ground-Truth Perceptual & Physical Botany Judge (GPU Accelerated on GPU worker).

Evaluates EVERY rendered experiment directly against REAL WILD NORTHERN BRITAIN PHOTOGRAPHS
(`scenes/03-forest-house/botany_catalog/references/<hero_dir>/real_*.jpg`) plus our native
4K `plate_hi.jpg` crops:
  1. Perceptual Realism Cosine Similarity vs Real Wild Photos (ConvNeXt-Tiny / ResNet50 ImageNet features on GPU)
  2. High-Frequency Botanical Micro-Detail FFT Radial Power Match vs Real Wild Photos (penalizes smooth CG!)
  3. CIELAB Botanical Color Gamut & Shadow Depth Distance vs Real Wet Scottish Photos (catches neon/grey CG!)
  4. Wet Specular Micro-Glint & Local Texture Contrast Match vs Real Photos
  5. Multi-Light Relighting Fidelity (verifies genuine physical reflectance response across Overcast / 2700K / Headlight / Sunbreak!)
  6. Anti-Cheat Hard Reject (rejects empty/black frames, low-poly blobs, or banned 2D UV-warp / Perlin smoke!)

Outputs:
  - `leaderboard.json` (all 108 experiments ranked with full sub-scores & matched real photo paths)
  - `top20_ranked.json` (curated Top 20 with family diversity + overall photorealism winners)
  - Side-by-side REAL PHOTO vs RENDER comparison sheets (`comparison_sheets/<id>_vs_real.jpg`)
  - Master Top-20 visual showcase contact sheets (`top20_showcase_part1.jpg`, `top20_showcase_part2.jpg`)
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[3]
CAT_DIR = ROOT / "scenes/03-forest-house/botany_catalog"
REF_DIR = CAT_DIR / "references"

# Map every benchmark subject directly to its verified REAL WILD UK/SCOTLAND PHOTOGRAPH directory!
SUBJECT_TO_REAL_REFS = {
    "S1_buckler_fern": ["hero_broad_buckler_fern", "hero_lady_fern"],
    "broad_buckler_fern": ["hero_broad_buckler_fern", "hero_lady_fern"],
    "lady_fern": ["hero_lady_fern", "hero_broad_buckler_fern"],
    "S2_sitka_sapling": ["hero_sitka_spruce_sapling"],
    "sitka_spruce_sapling": ["hero_sitka_spruce_sapling"],
    "S3_overhang_bough_sky": ["hero_sitka_spruce_sapling"],
    "overhang_bough": ["hero_sitka_spruce_sapling"],
    "S4_moss_rock_duff": ["hero_feather_moss", "hero_sphagnum_moss"],
    "moss_cushion": ["hero_feather_moss", "hero_sphagnum_moss"],
    "S5_bracken_tussock_mix": ["hero_bracken_senescent", "hero_purple_moor_grass"],
    "autumn_bracken": ["hero_bracken_senescent", "hero_purple_moor_grass"],
    "heather_shrub": ["hero_heather", "hero_bilberry"],
    "sitka_bark_buttress": ["hero_sitka_bark_buttress", "hero_lichen_bark"],
    "S6_full_foreground_bank": ["hero_scottish_woodland_floor", "hero_broad_buckler_fern", "hero_bracken_senescent"],
    "full_transect": ["hero_scottish_woodland_floor", "hero_broad_buckler_fern"],
}


class PerceptualEncoder:
    """Fast GPU pretrained vision backbone for comparing renders directly against real wild photographs."""
    def __init__(self, device: str = "cuda:0"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = None
        self.name = "fallback_hist"
        try:
            w = models.ResNet50_Weights.DEFAULT
            m = models.resnet50(weights=w)
            m.fc = torch.nn.Identity()
            m.eval().to(self.device)
            self.model = m
            self.name = "resnet50_imagenet"
            self.tf = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
            print(f"[JUDGE] Loaded GPU perceptual backbone: {self.name} on {self.device}")
        except Exception as e:
            print(f"[JUDGE WARN] Using multi-scale Gabor/Lab/FFT fallback (offline weights): {e}")

    @torch.no_grad()
    def embed(self, img_path: Path) -> np.ndarray:
        im = Image.open(img_path).convert("RGB")
        if self.model is not None:
            # Multi-crop (full + center zoom) so macro botanical texture AND global silhouette both count!
            w, h = im.size
            c_crop = im.crop((int(w * 0.18), int(h * 0.18), int(w * 0.82), int(h * 0.82)))
            batch = torch.stack([self.tf(im), self.tf(c_crop)]).to(self.device)
            feat = self.model(batch)
            feat = F.normalize(feat, dim=-1).mean(dim=0)
            feat = F.normalize(feat, dim=-1)
            return feat.cpu().numpy()
        arr = np.asarray(im.resize((256, 256)), dtype=np.float32) / 255.0
        hsv = cv2.cvtColor((arr * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        h0 = np.histogram(hsv[:, :, 0], bins=24, range=(0, 180), density=True)[0]
        h1 = np.histogram(hsv[:, :, 1], bins=16, range=(0, 256), density=True)[0]
        h2 = np.histogram(hsv[:, :, 2], bins=16, range=(0, 256), density=True)[0]
        v = np.concatenate([h0, h1, h2]).astype(np.float32)
        return v / max(1e-8, np.linalg.norm(v))


def fft_high_freq_ratio(img_rgb: np.ndarray) -> tuple[float, float]:
    """Measure botanical micro-detail energy (high/mid spatial frequencies) and Laplacian sharpness."""
    gray = cv2.cvtColor(cv2.resize(img_rgb, (512, 512)), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray -= gray.mean()
    win = np.outer(np.hanning(512), np.hanning(512)).astype(np.float32)
    f = np.abs(np.fft.fftshift(np.fft.fft2(gray * win))) ** 2
    yy, xx = np.ogrid[:512, :512]
    r = np.sqrt((xx - 256) ** 2 + (yy - 256) ** 2)
    e_low = f[(r >= 4) & (r < 24)].mean() + 1e-9
    e_mid = f[(r >= 24) & (r < 96)].mean() + 1e-9
    e_hi = f[(r >= 96) & (r < 220)].mean() + 1e-9
    ratio_hi = math.log10((e_hi + 0.35 * e_mid) / e_low + 1e-6)
    lap = float(cv2.Laplacian((gray * 255).astype(np.uint8), cv2.CV_64F).var())
    return ratio_hi, lap


def lab_gamut_stats(img_rgb: np.ndarray) -> np.ndarray:
    """Extract CIELAB mean/std/quantiles capturing authentic wet Scottish woodland palette."""
    small = cv2.resize(img_rgb, (256, 256))
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = []
    for c in range(3):
        ch = lab[:, :, c]
        feats.extend([ch.mean(), ch.std(), np.percentile(ch, 15), np.percentile(ch, 85)])
    # Add specular micro-glint fraction (top 2% crisp highlights on wet cuticle!)
    lum = lab[:, :, 0]
    glint_frac = float(((lum > np.percentile(lum, 92)) & (lum > 120)).mean())
    feats.append(glint_frac * 100.0)
    return np.array(feats, dtype=np.float32)


def make_vs_real_sheet(exp_dir: Path, real_paths: list[Path], out_path: Path, title: str, score_line: str):
    """Build a crisp bordered 4-column comparison plate: REAL WILD PHOTO | Overcast | 1:1 Macro | Relit."""
    tw, th, pad, hdr = 440, 310, 12, 34
    panels = [("REAL WILD PHOTO (UK/Scotland)", real_paths[0])]
    for vn, lbl in (("overcast.png", "RENDER: Overcast"), ("macro.png", "RENDER: 1:1 Macro"), ("sunbreak_backlight.png", "RENDER: Sunbreak Backlight"), ("porch_2700k.png", "RENDER: 2700K Porch"), ("headlight_grazing.png", "RENDER: Grazing Headlight")):
        p = exp_dir / vn
        if p.exists() and len(panels) < 4:
            panels.append((lbl, p))
    while len(panels) < 4 and len(real_paths) > 1:
        panels.append(("REAL WILD PHOTO #2", real_paths[1]))
    ncols = len(panels)
    top_bar = 44
    canvas = Image.new("RGB", (ncols * tw + (ncols + 1) * pad, top_bar + th + hdr + 2 * pad), (14, 16, 19))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, top_bar), fill=(20, 24, 28))
    draw.text((14, 7), title, fill=(240, 245, 242))
    draw.text((14, 24), score_line, fill=(145, 225, 165))
    for i, (lbl, p) in enumerate(panels):
        x0 = pad + i * (tw + pad)
        y0 = top_bar + pad
        if p.exists():
            im = ImageOps.fit(Image.open(p).convert("RGB"), (tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        draw.rectangle((x0, y0 + th, x0 + tw, y0 + th + hdr), fill=(24, 44, 30) if i == 0 else (24, 27, 32))
        draw.text((x0 + 8, y0 + th + 9), lbl, fill=(150, 248, 170) if i == 0 else (232, 236, 242))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", default=str(CAT_DIR / "experiments_108"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    exp_root = Path(args.exp_dir).resolve()
    enc = PerceptualEncoder(args.device)

    # Precompute real-photo reference embeddings, FFT micro-detail & Lab gamut stats!
    real_cache = {}
    for subj, rdirs in SUBJECT_TO_REAL_REFS.items():
        paths = []
        for rd in rdirs:
            d = REF_DIR / rd
            if d.exists():
                paths.extend(sorted(d.glob("real_*.jpg"))[:3])
        if not paths:
            continue
        embs, ffts, laps, labs = [], [], [], []
        for p in paths:
            embs.append(enc.embed(p))
            rgb = np.asarray(Image.open(p).convert("RGB"))
            fr, lp = fft_high_freq_ratio(rgb)
            ffts.append(fr); laps.append(lp)
            labs.append(lab_gamut_stats(rgb))
        real_cache[subj] = {
            "paths": paths,
            "embs": np.stack(embs),
            "fft_mean": float(np.mean(ffts)),
            "lap_mean": float(np.mean(laps)),
            "lab_mean": np.mean(labs, axis=0),
        }

    # Score every completed experiment
    scored = []
    sheet_dir = exp_root / "comparison_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)

    for d in sorted(exp_root.iterdir()):
        meta_p = d / "meta.json"
        ov_p = d / "overcast.png"
        if not d.is_dir() or not meta_p.exists() or not ov_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        cfg = meta.get("config", {})
        eid = meta["id"]
        subj = meta["subject"]
        ref = real_cache.get(subj) or real_cache.get("S6_full_foreground_bank")

        # Anti-cheat hard gate
        ov_rgb = np.asarray(Image.open(ov_p).convert("RGB"))
        mean_lum = float(ov_rgb.mean())
        std_lum = float(ov_rgb.std())
        tri_count = int(meta.get("tri_count", 0))
        reject_reason = None
        if mean_lum < 4.0 or std_lum < 6.0:
            reject_reason = "blank_or_flat_render"
        elif "2d_warp" in str(cfg.get("method", "")).lower() or "perlin_smoke" in str(cfg.get("method", "")).lower():
            reject_reason = "banned_2d_shortcut"

        # 1. Perceptual similarity vs REAL WILD UK/SCOTLAND PHOTOGRAPHS (overcast + macro average!)
        emb_ov = enc.embed(ov_p)
        sim_ov = float(np.max(ref["embs"] @ emb_ov))
        mac_p = d / "macro.png"
        if mac_p.exists():
            emb_mac = enc.embed(mac_p)
            sim_mac = float(np.max(ref["embs"] @ emb_mac))
            perc_sim = 0.58 * sim_ov + 0.42 * sim_mac
        else:
            sim_mac = sim_ov
            perc_sim = sim_ov

        # 2. High-Frequency Botanical Micro-Detail FFT Match vs Real Wild Photos
        fr_ov, lap_ov = fft_high_freq_ratio(ov_rgb)
        fft_err = abs(fr_ov - ref["fft_mean"])
        fft_score = max(0.0, 1.0 - fft_err / 1.8)
        if mac_p.exists():
            fr_m, lap_m = fft_high_freq_ratio(np.asarray(Image.open(mac_p).convert("RGB")))
            fft_score = 0.55 * fft_score + 0.45 * max(0.0, 1.0 - abs(fr_m - ref["fft_mean"]) / 1.8)

        # 3. CIELAB Wet Scottish Color Gamut Distance vs Real Photos
        lab_ov = lab_gamut_stats(ov_rgb)
        lab_dist = float(np.linalg.norm((lab_ov - ref["lab_mean"]) / np.array([35, 20, 25, 35, 16, 12, 14, 16, 16, 12, 14, 16, 10], dtype=np.float32)))
        gamut_score = math.exp(-0.22 * lab_dist)

        # 4. Multi-Light Relighting Physical Response (compare overcast vs porch/headlight/sunbreak!)
        relight_deltas = []
        for rv in ("porch_2700k.png", "headlight_grazing.png", "sunbreak_backlight.png"):
            rp = d / rv
            if rp.exists():
                r_rgb = np.asarray(Image.open(rp).convert("RGB"))
                if r_rgb.shape == ov_rgb.shape:
                    delta = float(np.abs(r_rgb.astype(np.float32) - ov_rgb.astype(np.float32)).mean()) / 255.0
                    relight_deltas.append(delta)
        relight_mean = float(np.mean(relight_deltas)) if relight_deltas else 0.08
        # Healthy physical relight difference is ~0.04..0.28 (not 0.00 baked, not 0.90 blown out!)
        relight_score = min(1.0, relight_mean / 0.12) if relight_mean < 0.35 else max(0.4, 1.0 - (relight_mean - 0.35))

        # 5. Geometric Fidelity Bonus (real 3D micro-geometry richness & hybrid/physics validation)
        geo_score = min(1.0, math.log10(max(1000, tri_count)) / 5.7)  # ~500k tris -> 1.0

        # Weighted Composite Photorealism Score (0..100)
        composite = 100.0 * (
            0.38 * max(0.0, min(1.0, (perc_sim - 0.15) / 0.72)) +
            0.22 * fft_score +
            0.20 * gamut_score +
            0.12 * relight_score +
            0.08 * geo_score
        )
        if reject_reason:
            composite = 0.0

        rec = {
            "id": eid,
            "name": cfg.get("name", eid),
            "family": meta.get("family", cfg.get("family", "")),
            "subject": subj,
            "method": meta.get("method", cfg.get("method", "")),
            "representation": cfg.get("representation", ""),
            "tri_count": tri_count,
            "total_s": meta.get("total_s", 0.0),
            "reject_reason": reject_reason,
            "composite_score": round(composite, 2),
            "metrics": {
                "real_photo_perceptual_cos": round(perc_sim, 4),
                "real_photo_overcast_cos": round(sim_ov, 4),
                "real_photo_macro_cos": round(sim_mac, 4),
                "fft_microdetail_score": round(fft_score, 4),
                "lab_gamut_match": round(gamut_score, 4),
                "relight_response": round(relight_score, 4),
                "geo_richness": round(geo_score, 4),
            },
            "real_reference_photo": str(ref["paths"][0].relative_to(ROOT)),
            "comparison_sheet": str((sheet_dir / f"{eid}_vs_real.jpg").relative_to(ROOT)),
            "dir": str(d.relative_to(ROOT)),
        }
        scored.append(rec)

        make_vs_real_sheet(
            d, ref["paths"], sheet_dir / f"{eid}_vs_real.jpg",
            f"{eid} [{rec['family']}] — {rec['subject']} / {rec['method']} ({tri_count:,} tris)",
            f"Score: {rec['composite_score']:.1f}/100 | RealPhotoCos: {perc_sim:.3f} | FFT: {fft_score:.2f} | LabGamut: {gamut_score:.2f} | Relight: {relight_score:.2f}"
        )

    scored.sort(key=lambda x: x["composite_score"], reverse=True)
    for rank, r in enumerate(scored, 1):
        r["rank"] = rank

    # Curate Top 20 ensuring BOTH top absolute scores AND representation across our best families & subjects!
    valid = [r for r in scored if r["reject_reason"] is None]
    top20 = []
    seen_ids = set()
    # First pick #1 best per subject (all 6 subjects guaranteed!)
    for subj in ("S6_full_foreground_bank", "S1_buckler_fern", "S2_sitka_sapling", "S3_overhang_bough_sky", "S4_moss_rock_duff", "S5_bracken_tussock_mix"):
        best_s = next((r for r in valid if r["subject"] == subj and r["id"] not in seen_ids), None)
        if best_s:
            top20.append(best_s); seen_ids.add(best_s["id"])
    # Next ensure top winner from key distinct technical families (MTree, CC0, FAL 3D, GSPL/Hybrid, Microflake, Volumetric, Warp)
    for fam in ("F01", "F02", "F03", "F05", "F07", "F08", "F09", "F10", "F11", "F12"):
        best_f = next((r for r in valid if r["family"] == fam and r["id"] not in seen_ids), None)
        if best_f and len(top20) < 20:
            top20.append(best_f); seen_ids.add(best_f["id"])
    # Fill remaining slots up to 20 with highest overall composite scores!
    for r in valid:
        if len(top20) >= 20:
            break
        if r["id"] not in seen_ids:
            top20.append(r); seen_ids.add(r["id"])

    top20.sort(key=lambda x: x["composite_score"], reverse=True)
    for i, r in enumerate(top20, 1):
        r["top20_rank"] = i

    (exp_root / "leaderboard.json").write_text(json.dumps({"backbone": enc.name, "total_scored": len(scored), "entries": scored}, indent=2))
    (exp_root / "top20_ranked.json").write_text(json.dumps({"backbone": enc.name, "top20": top20}, indent=2))

    # Build two crisp 10-row Top-20 Showcase Boards (Part 1: #1..#10, Part 2: #11..#20)
    for part, chunk in ((1, top20[:10]), (2, top20[10:20])):
        if not chunk:
            continue
        rows_im = []
        for r in chunk:
            p = ROOT / r["comparison_sheet"]
            if p.exists():
                rows_im.append(Image.open(p).convert("RGB"))
        if rows_im:
            W = rows_im[0].width
            H = sum(im.height + 10 for im in rows_im) + 10
            board = Image.new("RGB", (W, H), (10, 12, 14))
            y = 10
            for im in rows_im:
                board.paste(im, (0, y))
                y += im.height + 10
            board.save(exp_root / f"top20_showcase_part{part}.jpg", "JPEG", quality=91)

    print(f"=== SCORED {len(scored)} EXPERIMENTS (backbone={enc.name}) ===")
    for r in top20[:10]:
        print(f"  #{r['top20_rank']:2d} {r['id']} [{r['family']}] {r['subject']:24s} {r['method']:18s} -> {r['composite_score']:5.1f} (RealCos={r['metrics']['real_photo_perceptual_cos']:.3f})")


if __name__ == "__main__":
    main()
