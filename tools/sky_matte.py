#!/usr/bin/env python3
"""High-resolution GPU Sky/Foreground Alpha Matte Generator.

Combines three complementary vision models to solve hard silhouette/segmentation edges
(thin overhead wires, electrical drip-loops, twigs, foliage against sky) without
fragile hand-tuned color thresholds:
  1. SegFormer-B5 ADE20K (semantic sky probability — works at dusk, night, rain, overcast)
  2. MoGe-2 Depth (3D foreground vs far-background separation)
  3. ViTMatte-Base (hustvl/vitmatte-base-composition-1k) on native 1024x1024 4K tiles
     guided by an automatic morphological + local-contrast wire trimap -> sub-pixel alpha!

Usage (on GPU worker):
  python tools/sky_matte.py --image plate/albedo_dusk_hi.jpg --depth bundle/depth.png --out scratch/fg_alpha.png
"""
from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoImageProcessor,
    SegformerForSemanticSegmentation,
    VitMatteForImageMatting,
    VitMatteImageProcessor,
)


def compute_sky_alpha(
    rgb_path: Path,
    depth_path: Path | None = None,
    max_sky_v: float = 0.42,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (fg_alpha [H,W] float32 in [0,1], sky_prob [H,W] float32 in [0,1])."""
    im = Image.open(rgb_path).convert("RGB")
    W, H = im.size
    rgb_f = np.asarray(im, dtype=np.float32)

    # 1. Semantic sky segmentation (ADE20K class 2 = sky)
    seg_proc = AutoImageProcessor.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")
    seg_model = SegformerForSemanticSegmentation.from_pretrained(
        "nvidia/segformer-b5-finetuned-ade-640-640"
    ).to(device).eval()
    with torch.no_grad():
        inp = seg_proc(images=im, return_tensors="pt").to(device)
        logits = seg_model(**inp).logits
        probs = torch.softmax(
            torch.nn.functional.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)[0],
            dim=0,
        )
        sky_prob = probs[2].cpu().numpy()

    # 2. Fuse with MoGe-2 depth (if provided) to build a clean automatic trimap
    if depth_path is not None and depth_path.exists():
        depth = np.asarray(Image.open(depth_path).resize((W, H), Image.BILINEAR), dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        def_sky = ((sky_prob > 0.82) & (depth < 95.0)).astype(np.uint8)
        def_fg = ((sky_prob < 0.08) & (depth > 118.0)).astype(np.uint8)
    else:
        def_sky = (sky_prob > 0.85).astype(np.uint8)
        def_fg = (sky_prob < 0.05).astype(np.uint8)

    # Erode definite regions so silhouette edges & thin wires sit inside the unknown band (128)
    sure_sky = cv2.erode(def_sky, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37)))
    sure_fg = cv2.erode(def_fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

    # Protect thin dark cables/twigs crossing sure_sky by marking local-contrast lines as unknown
    local_med = cv2.GaussianBlur(rgb_f, (31, 31), 0)
    wire_cand = ((local_med.mean(axis=2) - rgb_f.mean(axis=2)) > 16.0).astype(np.uint8)
    wire_band = cv2.dilate(wire_cand, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    sure_sky[wire_band > 0] = 0

    trimap = np.full((H, W), 128, dtype=np.uint8)
    trimap[sure_sky > 0] = 0
    trimap[sure_fg > 0] = 255
    h_strip = min(H, int(max_sky_v * H))
    trimap[h_strip:, :] = 255

    # 3. Tiled native-4K ViTMatte-Base continuous sub-pixel alpha matting
    mat_proc = VitMatteImageProcessor.from_pretrained("hustvl/vitmatte-base-composition-1k")
    mat_model = VitMatteForImageMatting.from_pretrained("hustvl/vitmatte-base-composition-1k").to(device).eval()

    tile_w, stride = 1024, 768
    acc = np.zeros((h_strip, W), dtype=np.float32)
    wgt = np.zeros((h_strip, W), dtype=np.float32)
    xs = list(range(0, max(1, W - tile_w), stride)) + [max(0, W - tile_w)]
    ys = [0] if h_strip <= 1024 else [0, max(0, h_strip - 1024)]

    for x0 in xs:
        x1 = min(W, x0 + tile_w)
        wx = np.hanning(x1 - x0)[None, :] + 0.05
        for y0 in ys:
            y1 = min(h_strip, y0 + 1024)
            tri = trimap[y0:y1, x0:x1]
            if (tri == 128).sum() == 0:
                a = (tri > 127).astype(np.float32)
            else:
                crop = im.crop((x0, y0, x1, y1))
                inputs = mat_proc(images=crop, trimaps=Image.fromarray(tri), return_tensors="pt").to(device)
                with torch.no_grad():
                    a = mat_model(**inputs).alphas[0, 0].cpu().numpy()[: y1 - y0, : x1 - x0]
            wy = (np.hanning(y1 - y0)[:, None] + 0.05) if len(ys) > 1 else np.ones((y1 - y0, 1), dtype=np.float32)
            w2 = wx * wy
            acc[y0:y1, x0:x1] += a * w2
            wgt[y0:y1, x0:x1] += w2

    fg_alpha = np.ones((H, W), dtype=np.float32)
    fg_alpha[:h_strip, :] = np.clip(acc / np.maximum(wgt, 1e-5), 0.0, 1.0)
    return fg_alpha, sky_prob


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--depth", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-sky-v", type=float, default=0.42)
    args = ap.parse_args()
    fg_alpha, _ = compute_sky_alpha(args.image, args.depth, max_sky_v=args.max_sky_v)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((fg_alpha * 255.0).round().clip(0, 255).astype(np.uint8)).save(args.out)
    print(f"Wrote {args.out} ({fg_alpha.shape[1]}x{fg_alpha.shape[0]}, sky={(fg_alpha < 0.5).mean()*100:.2f}%)")


if __name__ == "__main__":
    main()
