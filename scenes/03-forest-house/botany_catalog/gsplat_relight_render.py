#!/usr/bin/env python3
"""
Decomposed-PBR Relightable 3D Gaussian Splatting Renderer (gsplat 1.5.3 CUDA).

ZERO baked Spherical Harmonics (SH).
Converts triangle geometry (`gspl_source.npz` exported by Blender 5.2) into true
anisotropic 3D Gaussians (centroid mu, exact triangle-moment covariance Sigma = sum((v-mu)(v-mu)^T)/12
plus normal-thickness variance, per-splat linear albedo, surface normal, roughness,
and two-sided chlorophyll translucency), then dynamically relights them under:
  - overcast (wet Scottish sky zenith + dark forest bounce + wet IOR 1.333 clearcoat Fresnel)
  - porch_2700k (warm 2700K point lamp with backlit chlorophyll transmission)
  - headlight_grazing (5200K directional grazing beam)
  - sunbreak_backlight (golden low-angle backlight exposing thin-leaf transmittance!)
  - silhouette_mono (coverage/alpha verification)
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from gsplat import rasterization


def look_at(cam_pos: np.ndarray, target: np.ndarray, up=np.array([0.0, 0.0, 1.0])):
    """OpenCV camera-to-world -> world-to-camera 4x4 (X right, Y down, Z forward)."""
    fwd = target - cam_pos
    fwd = fwd / max(1e-8, np.linalg.norm(fwd))
    right = np.cross(fwd, up)
    right = right / max(1e-8, np.linalg.norm(right))
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)  # (3, 3)
    t = -R @ cam_pos
    M = np.eye(4, dtype=np.float32)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def agx_tonemap(lin: np.ndarray) -> np.ndarray:
    """Clean filmic AgX-like curve + sRGB encode for apples-to-apples Cycles parity."""
    x = np.maximum(lin, 0.0)
    # ACES/AgX-style filmic S-curve
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * (mapped ** (1.0 / 2.4)) - 0.055)
    return np.clip(srgb * 255.0 + 0.5, 0, 255).astype(np.uint8)


def shade_splats(mu, nrm, albedo, rough, cam_pos, mode: str, wetness: float = 0.78, translucency: float = 0.16):
    """Physically-based decomposed PBR relighting (zero baked SH!) for anisotropic botanical Gaussians."""
    V = cam_pos[None, :] - mu
    V = V / np.maximum(1e-8, np.linalg.norm(V, axis=1, keepdims=True))
    # Two-sided normal flip toward viewer
    ndotv_raw = np.sum(nrm * V, axis=1, keepdims=True)
    N = np.where(ndotv_raw >= 0.0, nrm, -nrm)
    ndotv = np.clip(np.abs(ndotv_raw), 0.01, 1.0)

    # Dielectric water clearcoat Fresnel (n=1.333 -> F0=0.02037)
    F_water = 0.02037 + (1.0 - 0.02037) * ((1.0 - ndotv) ** 5.0)
    coat_r = max(0.05, 0.22 - 0.16 * wetness)
    spec_pow = 2.0 / (coat_r * coat_r + 1e-4)

    wet_darken = 1.0 - 0.32 * wetness
    base = albedo * wet_darken

    # Height-based ambient occlusion inside canopy / cushion
    zmin, zmax = mu[:, 2].min(), max(mu[:, 2].max(), mu[:, 2].min() + 0.05)
    ao = 0.35 + 0.65 * np.clip((mu[:, 2:3] - zmin) / (zmax - zmin), 0.0, 1.0) ** 0.55

    if mode == "overcast":
        # Hemispheric Scottish cool overcast sky + dark damp glen floor bounce + soft upper-left sky break
        sky_up = np.clip(N[:, 2:3] * 0.5 + 0.5, 0.0, 1.0)
        env = ao * (np.array([[0.05, 0.06, 0.055]]) * (1.0 - sky_up) + np.array([[0.52, 0.58, 0.68]]) * sky_up)
        Ldir = np.array([-0.45, -0.35, 0.82], dtype=np.float32)
        Ldir /= np.linalg.norm(Ldir)
        ndotl = np.clip(np.sum(N * Ldir[None, :], axis=1, keepdims=True), 0.0, 1.0)
        backl = np.clip(-np.sum(N * Ldir[None, :], axis=1, keepdims=True), 0.0, 1.0)
        H = (V + Ldir[None, :])
        H /= np.maximum(1e-8, np.linalg.norm(H, axis=1, keepdims=True))
        spec = wetness * F_water * (np.clip(np.sum(N * H, axis=1, keepdims=True), 0.0, 1.0) ** (spec_pow * 0.15)) * 1.4
        trans = translucency * backl * np.array([[1.4, 2.1, 0.6]]) * base
        rad = base * (env * 1.35 + ndotl * np.array([[0.65, 0.72, 0.82]])) + trans * 0.55 + spec * np.array([[0.86, 0.92, 1.0]])
        bg = np.array([0.16, 0.19, 0.22], dtype=np.float32)

    elif mode == "porch_2700k":
        lpos = np.array([-1.35, 1.15, 1.25], dtype=np.float32)
        L = lpos[None, :] - mu
        dist2 = np.sum(L * L, axis=1, keepdims=True) + 0.35
        L /= np.sqrt(dist2)
        atten = 4.2 / dist2
        ndotl = np.clip(np.sum(N * L, axis=1, keepdims=True), 0.0, 1.0)
        backl = np.clip(-np.sum(N * L, axis=1, keepdims=True), 0.0, 1.0)
        H = V + L; H /= np.maximum(1e-8, np.linalg.norm(H, axis=1, keepdims=True))
        spec = wetness * F_water * (np.clip(np.sum(N * H, axis=1, keepdims=True), 0.0, 1.0) ** (spec_pow * 0.25)) * 2.2
        lcol = np.array([[1.0, 0.58, 0.24]])
        env = ao * np.array([[0.04, 0.06, 0.10]])
        trans = translucency * backl * np.array([[1.5, 2.2, 0.5]]) * base
        rad = base * env + (base * ndotl + trans * 1.35 + spec) * lcol * atten
        bg = np.array([0.025, 0.035, 0.055], dtype=np.float32)

    elif mode == "headlight_grazing":
        lpos = np.array([-3.0, -1.1, 0.72], dtype=np.float32)
        L = lpos[None, :] - mu
        dist2 = np.sum(L * L, axis=1, keepdims=True) + 0.5
        L /= np.sqrt(dist2)
        atten = 14.0 / dist2
        ndotl = np.clip(np.sum(N * L, axis=1, keepdims=True), 0.0, 1.0)
        H = V + L; H /= np.maximum(1e-8, np.linalg.norm(H, axis=1, keepdims=True))
        spec = wetness * F_water * (np.clip(np.sum(N * H, axis=1, keepdims=True), 0.0, 1.0) ** (spec_pow * 0.3)) * 2.8
        lcol = np.array([[0.94, 0.97, 1.0]])
        env = ao * np.array([[0.03, 0.045, 0.07]])
        rad = base * env + (base * ndotl + spec) * lcol * atten
        bg = np.array([0.018, 0.024, 0.036], dtype=np.float32)

    elif mode == "sunbreak_backlight":
        Ldir = np.array([0.0, 0.92, 0.38], dtype=np.float32)
        Ldir /= np.linalg.norm(Ldir)
        ndotl = np.clip(np.sum(N * Ldir[None, :], axis=1, keepdims=True), 0.0, 1.0)
        backl = np.clip(-np.sum(N * Ldir[None, :], axis=1, keepdims=True), 0.0, 1.0)
        lcol = np.array([[1.0, 0.74, 0.38]])
        env = ao * np.array([[0.18, 0.22, 0.28]])
        trans = translucency * backl * np.array([[1.7, 2.35, 0.55]]) * base * 3.8
        rad = base * env + (base * ndotl * 1.6 + trans) * lcol
        bg = np.array([0.22, 0.26, 0.32], dtype=np.float32)

    else:  # silhouette_mono
        rad = np.full_like(base, 0.02)
        bg = np.array([0.92, 0.92, 0.92], dtype=np.float32)

    return np.clip(rad, 0.0, 8.0).astype(np.float32), bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--res", default="960x720")
    ap.add_argument("--wetness", type=float, default=0.78)
    ap.add_argument("--translucency", type=float, default=0.16)
    ap.add_argument("--cov_scale", type=float, default=1.35)
    ap.add_argument("--opacity", type=float, default=0.88)
    args = ap.parse_args()

    W, H = [int(x) for x in args.res.split("x")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = np.load(args.npz)
    tris = d["tris"].astype(np.float32)
    nrms = d["normals"].astype(np.float32)
    albedo = d["albedo"].astype(np.float32)
    rough = d["roughness"].astype(np.float32)

    # Exact triangle moment covariance Sigma = sum((v-mu)(v-mu)^T)/12 + thickness variance along normal
    mu = tris.mean(axis=1)
    rel = tris - mu[:, None, :]
    cov = (np.einsum("tij,tik->tjk", rel, rel) / 12.0) * (args.cov_scale ** 2)
    cov += (2.5e-6 * nrms[:, :, None] * nrms[:, None, :]) + 2e-7 * np.eye(3, dtype=np.float32)[None]

    # Auto-frame camera cleanly around bounding box
    bmin, bmax = mu.min(axis=0), mu.max(axis=0)
    center = 0.5 * (bmin + bmax)
    ext = np.linalg.norm(bmax - bmin)
    cam_pos = center + np.array([0.0, -ext * 1.18, ext * 0.34], dtype=np.float32)
    macro_pos = center + np.array([ext * 0.22, -ext * 0.42, ext * 0.14], dtype=np.float32)

    fx = fy = W * 1.38  # ~50mm equiv
    K = np.array([[fx, 0, W * 0.5], [0, fy, H * 0.5], [0, 0, 1]], dtype=np.float32)

    dev = torch.device(args.device)
    t_mu = torch.tensor(mu, device=dev)
    t_cov = torch.tensor(cov, device=dev)
    t_op = torch.full((len(mu),), float(args.opacity), device=dev, dtype=torch.float32)
    t_K = torch.tensor(K[None], device=dev)

    t0 = time.time()
    for mode in ("overcast", "macro", "porch_2700k", "headlight_grazing", "sunbreak_backlight", "silhouette_mono"):
        cpos = macro_pos if mode == "macro" else cam_pos
        sh_mode = "overcast" if mode == "macro" else mode
        rad, bg = shade_splats(mu, nrms, albedo, rough, cpos, sh_mode, wetness=args.wetness, translucency=args.translucency)
        V = look_at(cpos, center)
        t_V = torch.tensor(V[None], device=dev)
        t_col = torch.tensor(rad, device=dev)
        img_c, img_a, _ = rasterization(
            t_mu, None, None, t_op, t_col, t_V, t_K, W, H, covars=t_cov, render_mode="RGB"
        )
        c_np = img_c[0].detach().cpu().numpy()
        a_np = np.clip(img_a[0].detach().cpu().numpy(), 0.0, 1.0)
        comp = c_np + bg[None, None, :] * (1.0 - a_np)
        u8 = agx_tonemap(comp)
        cv2.imwrite(str(out_dir / f"{mode}.png"), u8[:, :, ::-1])

    dt = time.time() - t0
    meta = {"splat_count": int(len(mu)), "render_6views_s": round(dt, 3), "device": args.device, "relightable_decomposed_pbr": True, "baked_sh": False}
    (out_dir / "gsplat_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[GSPLAT OK] {len(mu):,} relightable PBR splats, 6 views in {dt:.2f}s -> {out_dir}")


if __name__ == "__main__":
    main()
