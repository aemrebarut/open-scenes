"""Nano Banana 3 (gemini-nano-banana-3) Promptable Visual Perception & Masked Editing library.

Provides clean, zero-SDK REST bindings to the official Google AI Studio Interactions API
(v1beta/interactions with lossless PNG output) + generateContent fallback, along with
deterministic decoders and Macro-Anchored Reoriented Normal Mapping (RNM) fusion for Open Scenes.

Capabilities:
  - Camera-space 3D surface normals (strips lighting, shadows, and albedo/moss stains)
  - Steerable monocular metric depth (through-glass vs glass-surface, 16-stop rainbow -> meters)
  - Dense instance / semantic segmentation (flat solid colors on pure black -> binary masks)
  - Native transparent RGBA cutouts (background="TRANSPARENT", preserves foliage/hair/wires)
  - Hard mask-based editing (BASE_IMAGE + binary PNG MASK, preserves 100% of unmasked pixels)
  - Macro-Anchored RNM normal fusion (locks macro planes to calibrated Blender/MoGe-2 geometry
    while injecting Nano Banana 3's photogrammetry-grade 3D micro/meso normal relief)

CLI usage:
  python3 harness/lib/nano_banana_3.py normals <input_img> <out.png> [--size 2K] [--hint "..."]
  python3 harness/lib/nano_banana_3.py depth   <input_img> <out.png> [--glass through|surface] [--npy out.npy]
  python3 harness/lib/nano_banana_3.py segment <input_img> <out.png> --target "all windows and stone walls"
  python3 harness/lib/nano_banana_3.py cutout  <input_img> <out.png> --target "the utility pole and wires"
  python3 harness/lib/nano_banana_3.py hard-mask <base.png> <mask.png> <out.png> --prompt "..."
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

MODEL = "gemini-nano-banana-3"
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GENERATE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
API_REVISION = "2026-05-20"

# Official 16-stop Nano Banana 3 metric depth rainbow contract (distance_m, (R, G, B))
DEPTH_STOPS_M = np.array(
    [0.0, 0.38, 0.80, 1.28, 1.83, 2.47, 3.23, 4.14, 5.28, 6.73, 8.71, 11.6, 16.5, 27.4, 50.0, 120.0],
    dtype=np.float32,
)
DEPTH_STOPS_RGB = np.array(
    [
        [0, 0, 0],        # 0.00m black
        [128, 0, 0],      # 0.38m dark red
        [255, 0, 0],      # 0.80m red
        [255, 128, 0],    # 1.28m orange
        [255, 255, 0],    # 1.83m yellow
        [128, 255, 0],    # 2.47m yellow-green
        [0, 255, 0],      # 3.23m green
        [0, 255, 128],    # 4.14m aquamarine
        [0, 255, 255],    # 5.28m cyan
        [0, 128, 255],    # 6.73m sky blue
        [0, 0, 255],      # 8.71m blue
        [128, 0, 255],    # 11.6m violet
        [255, 0, 255],    # 16.5m magenta
        [255, 105, 210],  # 27.4m pink
        [255, 195, 235],  # 50.0m pale pink
        [255, 255, 255],  # inf   white
    ],
    dtype=np.float32,
) / 255.0

NORMALS_PROMPT_BASE = (
    "Generate a camera-space 3D surface normal map aligned 1:1 with every "
    "pixel of this image (+x right, +y up, +z toward viewer; "
    "R = (1 - nx)/2 * 255, G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): "
    "camera-facing (+Z) is light blue (128, 128, 255), left-facing (-X) is "
    "pinkish red (255, 128, 128), right-facing (+X) is teal (0, 128, 128), "
    "upward-facing (+Y) is light green (128, 255, 128), downward-facing (-Y) "
    "is purple (128, 0, 128), tilted up+camera is pale cyan (128, 218, 218), "
    "tilted left+camera is orchid pink (218, 128, 218), and tilted "
    "right+camera is medium blue (37, 128, 218), blending smoothly across "
    "curves while stripping away all lighting, shadows, and textures."
)

DEPTH_PROMPT_BASE = (
    "Produce a metric depth map of this image using a continuous rainbow "
    "gradient: black at 0m, dark red at 0.38m, red at 0.80m, orange at 1.28m, "
    "yellow at 1.83m, yellow-green at 2.47m, green at 3.23m, aquamarine at "
    "4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m, violet at 11.6m, "
    "magenta at 16.5m, pink at 27.4m, pale pink at 50m, and white at infinity. "
    "Blend depth smoothly without original colors, textures, or shadows."
)


def load_gemini_api_key(repo_root: Path | None = None) -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    roots = [repo_root] if repo_root else [Path.cwd(), Path(__file__).resolve().parents[2]]
    for root in roots:
        env_p = root / ".env"
        if env_p.exists():
            for line in env_p.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    if k.strip() == "GEMINI_API_KEY" and v.strip():
                        return v.strip().strip('"').strip("'")
    raise RuntimeError("GEMINI_API_KEY not found in environment or .env")


def _encode_image_png_b64(img_path: Path, max_side: int | None = None) -> tuple[str, tuple[int, int]]:
    im = Image.open(img_path)
    orig_size = im.size
    if max_side and max(im.size) > max_side:
        scale = max_side / max(im.size)
        im = im.resize((int(round(im.width * scale)), int(round(im.height * scale))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), orig_size


def call_nb3_interactions(
    img_path: Path,
    prompt: str,
    *,
    api_key: str | None = None,
    image_size: str = "2K",
    thinking_level: str = "high",
    background: str | None = None,
    max_input_side: int = 2048,
    timeout: int = 240,
) -> bytes:
    """Call gemini-nano-banana-3 via Interactions API for lossless image/png output."""
    api_key = api_key or load_gemini_api_key()
    b64, _ = _encode_image_png_b64(img_path, max_side=max_input_side)
    resp_fmt: dict = {
        "type": "image",
        "mime_type": "image/png",
        "image_size": image_size,
    }
    if background:
        resp_fmt["background"] = background.lower()

    body = {
        "model": MODEL,
        "input": [
            {"type": "image", "mime_type": "image/png", "data": b64},
            {"type": "text", "text": prompt},
        ],
        "generation_config": {"thinking_level": thinking_level.lower()},
        "response_format": resp_fmt,
    }
    req = urllib.request.Request(
        INTERACTIONS_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
            "Api-Revision": API_REVISION,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        for st in res.get("steps", []):
            if st.get("type") == "model_output":
                for c in st.get("content", []):
                    if c.get("type") == "image" and c.get("data"):
                        return base64.b64decode(c["data"])
        for c in res.get("outputs", []):
            if c.get("type") == "image" and c.get("data"):
                return base64.b64decode(c["data"])
        raise RuntimeError(f"Interactions API returned no image (keys={list(res.keys())})")
    except urllib.error.HTTPError as e:
        err_txt = e.read().decode("utf-8", errors="ignore")[:500]
        if background or e.code in (400, 404):
            # Fallback to generateContent v1beta
            return call_nb3_generate_content(
                img_path, prompt, api_key=api_key, image_size=image_size,
                thinking_level=thinking_level.upper(), background=background,
                max_input_side=max_input_side, timeout=timeout,
            )
        raise RuntimeError(f"Nano Banana 3 Interactions HTTP {e.code}: {err_txt}") from e


def call_nb3_generate_content(
    img_path: Path,
    prompt: str,
    *,
    api_key: str | None = None,
    image_size: str = "2K",
    thinking_level: str = "HIGH",
    background: str | None = None,
    mask_path: Path | None = None,
    max_input_side: int = 2048,
    timeout: int = 240,
) -> bytes:
    """Call gemini-nano-banana-3 via v1beta generateContent (supports hard masks & transparent cutouts)."""
    api_key = api_key or load_gemini_api_key()
    b64, _ = _encode_image_png_b64(img_path, max_side=max_input_side if mask_path is None else None)
    parts: list[dict] = []
    if mask_path is not None:
        mb64, _ = _encode_image_png_b64(mask_path, max_side=None)
        parts.append({
            "inlineData": {"mimeType": "image/png", "data": b64},
            "imageMetadata": {"referenceType": "BASE_IMAGE"},
        })
        parts.append({
            "inlineData": {"mimeType": "image/png", "data": mb64},
            "imageMetadata": {"referenceType": "MASK"},
        })
    else:
        parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
    parts.append({"text": prompt})

    img_cfg: dict = {"imageSize": image_size}
    if background:
        img_cfg["background"] = background.upper()

    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "thinkingConfig": {"thinkingLevel": thinking_level.upper()},
            "imageConfig": img_cfg,
        },
    }
    req = urllib.request.Request(
        GENERATE_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    for p in res["candidates"][0]["content"]["parts"]:
        if p.get("thought"):
            continue
        if "inlineData" in p and p["inlineData"].get("data"):
            return base64.b64decode(p["inlineData"]["data"])
    raise RuntimeError(f"generateContent returned no image: {str(res)[:400]}")


# -----------------------------------------------------------------------------
# Deterministic Decoders & Macro-Anchored RNM Normal Fusion
# -----------------------------------------------------------------------------

def _norm3(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def decode_nb3_normals(
    nb3_img: Image.Image | Path | np.ndarray,
    target_wh: tuple[int, int] | None = None,
    *,
    R_c2w: np.ndarray | None = None,
    opengl_cam: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode Nano Banana 3 camera-space normal PNG into unit vectors and valid mask.

    NB3 prompt contract: +x right, +y up, +z toward viewer:
      R = (1 - nx)/2 => nx = 1 - 2*R
      G = (1 + ny)/2 => ny = 2*G - 1
      B = (1 + nz)/2 => nz = 2*B - 1

    Returns:
      (normals [H, W, 3] float32, valid [H, W] bool where pure-black sky pixels are False).
      If R_c2w is provided, rotates camera-space normals into world space (assuming
      camera +x right, +y up, -z toward viewer when opengl_cam=True, or OpenCV +y down
      when opengl_cam=False).
    """
    if isinstance(nb3_img, (str, Path)):
        im = Image.open(nb3_img).convert("RGB")
    elif isinstance(nb3_img, Image.Image):
        im = nb3_img.convert("RGB")
    else:
        im = Image.fromarray(nb3_img).convert("RGB")
    if target_wh is not None and im.size != target_wh:
        im = im.resize(target_wh, Image.LANCZOS)
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    valid = (rgb.max(axis=-1) > 0.03)
    nx = 1.0 - 2.0 * rgb[..., 0]
    ny = 2.0 * rgb[..., 1] - 1.0
    nz = 2.0 * rgb[..., 2] - 1.0
    if R_c2w is not None:
        n_cam = np.stack([nx, ny if opengl_cam else -ny, -nz], axis=-1)
        n_cam = _norm3(n_cam)
        n_out = _norm3(np.einsum("ij,hwj->hwi", np.asarray(R_c2w, dtype=np.float32), n_cam))
    else:
        # OpenGL camera-space normal (+x right, +y up, +z toward viewer)
        n_out = _norm3(np.stack([nx, ny, nz], axis=-1))
    return n_out.astype(np.float32), valid


def _box_blur_3(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable 3-pass box blur approximating Gaussian smoothing (pure numpy/scipy-free)."""
    if radius <= 0:
        return arr.copy()
    try:
        import cv2
        k = radius * 2 + 1
        return cv2.GaussianBlur(arr, (k, k), radius * 0.5)
    except Exception:
        # Pure numpy separable fallback
        out = arr.copy()
        for _ in range(2):
            pad = np.pad(out, ((0, 0), (radius, radius), (0, 0)), mode="edge")
            cs = np.cumsum(pad, axis=1)
            out = (cs[:, 2 * radius:, :] - np.pad(cs[:, :-2 * radius, :], ((0, 0), (1, 0), (0, 0)))[:, :-1, :]) / (2 * radius)
            pad = np.pad(out, ((radius, radius), (0, 0), (0, 0)), mode="edge")
            cs = np.cumsum(pad, axis=0)
            out = (cs[2 * radius:, :, :] - np.pad(cs[:-2 * radius, :, :], ((1, 0), (0, 0), (0, 0)))[:-1, :, :]) / (2 * radius)
        return out


def _rotate_vec_between(u_from: np.ndarray, u_to: np.ndarray, v: np.ndarray, gain: float = 1.0, max_ang: float = 0.58) -> np.ndarray:
    """Rotate vector field v by the exact shortest-arc rotation from unit u_from -> u_to (smoothly bounded)."""
    dot = np.clip(np.sum(u_from * u_to, axis=-1, keepdims=True), -1.0, 1.0)
    axis = np.cross(u_from, u_to)
    sin_a = np.linalg.norm(axis, axis=-1, keepdims=True)
    raw_ang = np.arctan2(sin_a, dot) * gain
    # Smooth tanh bound prevents hard silhouette creases or inverted grazing normals
    ang = max_ang * np.tanh(raw_ang / max(max_ang, 1e-4))
    k = axis / np.maximum(sin_a, 1e-6)
    c = np.cos(ang)
    s = np.sin(ang)
    k_dot_v = np.sum(k * v, axis=-1, keepdims=True)
    rot = v * c + np.cross(k, v) * s + k * k_dot_v * (1.0 - c)
    return _norm3(np.where(sin_a > 1e-5, rot, v))


def fuse_macro_with_nb3_normals(
    macro_n: np.ndarray,
    nb3_n: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    detail_sigma_px: float = 14.0,
    detail_gain: float = 1.0,
    meso_blend: float = 0.0,
    auto_flip_x: bool = True,
    camera_space_z_floor: float | None = None,
) -> np.ndarray:
    """Macro-Anchored Reoriented Normal Fusion:

    Preserves 100% of the camera-calibrated macro plane orientation from `macro_n`
    (Blender proxy / MoGe-2), while transferring Nano Banana 3's true 3D geometric
    micro + meso normal relief (`rot(nb3_lowpass -> nb3_n)`) onto `macro_n`.
    """
    m = _norm3(macro_n.astype(np.float32))
    n = _norm3(nb3_n.astype(np.float32))

    # Optional per-region horizontal sign alignment ONLY on steep side-facing macro walls (|m.x| > 0.45)
    # so dark side walls with flipped R-sign align cleanly without ever disturbing front-facing surfaces!
    if auto_flip_x:
        r_chk = max(12, int(round(detail_sigma_px * 3.0)))
        m_sm = _norm3(_box_blur_3(m, r_chk))
        n_sm = _norm3(_box_blur_3(n, r_chk))
        n_flip = n.copy()
        n_flip[..., 0] = -n_flip[..., 0]
        nf_sm = _norm3(_box_blur_3(n_flip, r_chk))
        dot_orig = np.sum(m_sm * n_sm, axis=-1)
        dot_flip = np.sum(m_sm * nf_sm, axis=-1)
        is_side_wall = np.abs(m_sm[..., 0]) > 0.45
        use_flip = (is_side_wall & (dot_flip > dot_orig + 0.45))[..., None]
        n = np.where(use_flip, n_flip, n)

    # Edge-preserving low-pass of NB3 normals to isolate true micro/meso geometric relief
    try:
        import cv2
        d = max(5, int(round(detail_sigma_px * 2)) | 1)
        n_u8 = np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        nb_u8 = cv2.bilateralFilter(n_u8, d=min(d, 25), sigmaColor=36, sigmaSpace=detail_sigma_px)
        n_base = _norm3(nb_u8.astype(np.float32) / 255.0 * 2.0 - 1.0)
    except Exception:
        n_base = _norm3(_box_blur_3(n, max(4, int(round(detail_sigma_px)))))

    # Suppress detail rotation across hard bilateral discontinuities (>55 deg jump in NB3) so curbs stay crisp!
    jump_cos = np.sum(n_base * n, axis=-1, keepdims=True)
    edge_gate = np.clip((jump_cos - 0.55) / 0.30, 0.0, 1.0)
    fused = _rotate_vec_between(n_base, n, m, gain=detail_gain * edge_gate)

    if meso_blend > 0.0:
        agree = np.clip((np.sum(m * n, axis=-1, keepdims=True) - 0.62) / 0.30, 0.0, 1.0)
        fused = _norm3(fused * (1.0 - meso_blend * agree) + n * (meso_blend * agree))

    if camera_space_z_floor is not None:
        fused[..., 2] = np.maximum(fused[..., 2], float(camera_space_z_floor))
        fused = _norm3(fused)

    if valid_mask is not None:
        vm = valid_mask.astype(bool)[..., None]
        fused = np.where(vm, fused, m)
    return fused.astype(np.float32)


def decode_nb3_metric_depth(
    depth_img: Image.Image | Path | np.ndarray,
    target_wh: tuple[int, int] | None = None,
) -> np.ndarray:
    """Invert the official 16-stop Nano Banana 3 rainbow colormap into float32 metric depth (meters)."""
    if isinstance(depth_img, (str, Path)):
        im = Image.open(depth_img).convert("RGB")
    elif isinstance(depth_img, Image.Image):
        im = depth_img.convert("RGB")
    else:
        im = Image.fromarray(depth_img).convert("RGB")
    if target_wh is not None and im.size != target_wh:
        im = im.resize(target_wh, Image.BILINEAR)
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    H, W, _ = rgb.shape
    flat = rgb.reshape(-1, 3)

    # Project each pixel onto the closest piecewise-linear segment of DEPTH_STOPS_RGB
    best_d2 = np.full(flat.shape[0], np.inf, dtype=np.float32)
    best_m = np.full(flat.shape[0], 50.0, dtype=np.float32)
    log_stops = np.log(np.maximum(DEPTH_STOPS_M, 0.05))
    for i in range(len(DEPTH_STOPS_RGB) - 1):
        c0 = DEPTH_STOPS_RGB[i]
        c1 = DEPTH_STOPS_RGB[i + 1]
        seg = c1 - c0
        seg2 = float(np.dot(seg, seg)) + 1e-8
        t = np.clip(np.sum((flat - c0) * seg, axis=-1) / seg2, 0.0, 1.0)
        proj = c0 + t[:, None] * seg
        d2 = np.sum((flat - proj) ** 2, axis=-1)
        better = d2 < best_d2
        if np.any(better):
            best_d2[better] = d2[better]
            if i == 0:
                best_m[better] = t[better] * DEPTH_STOPS_M[1]
            else:
                best_m[better] = np.exp(log_stops[i] * (1.0 - t[better]) + log_stops[i + 1] * t[better])
    return best_m.reshape(H, W)


def main():
    ap = argparse.ArgumentParser(description="Nano Banana 3 promptable visual perception CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_n = sub.add_parser("normals", help="Predict camera-space 3D surface normals (lossless PNG)")
    p_n.add_argument("input", type=Path)
    p_n.add_argument("output", type=Path)
    p_n.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])
    p_n.add_argument("--hint", default="", help="Optional geometry steering hint")

    p_d = sub.add_parser("depth", help="Predict steerable monocular metric depth (lossless PNG + optional .npy meters)")
    p_d.add_argument("input", type=Path)
    p_d.add_argument("output", type=Path)
    p_d.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])
    p_d.add_argument("--glass", default="through", choices=["through", "surface"])
    p_d.add_argument("--npy", type=Path, default=None, help="Optional float32 meters output (.npy)")

    p_s = sub.add_parser("segment", help="Promptable dense flat-color segmentation on black")
    p_s.add_argument("input", type=Path)
    p_s.add_argument("output", type=Path)
    p_s.add_argument("--target", required=True, help="What to segment in distinct solid colors")
    p_s.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])

    p_c = sub.add_parser("cutout", help="Native transparent RGBA cutout at original canvas position")
    p_c.add_argument("input", type=Path)
    p_c.add_argument("output", type=Path)
    p_c.add_argument("--target", required=True, help="Object(s) to extract onto transparent background")
    p_c.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])

    p_m = sub.add_parser("hard-mask", help="Hard mask-based edit preserving 100%% of black pixels")
    p_m.add_argument("base", type=Path)
    p_m.add_argument("mask", type=Path)
    p_m.add_argument("output", type=Path)
    p_m.add_argument("--prompt", required=True)
    p_m.add_argument("--size", default="2K", choices=["1K", "2K", "4K"])

    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.cmd == "normals":
        prompt = NORMALS_PROMPT_BASE + ((" " + args.hint.strip()) if args.hint.strip() else "")
        data = call_nb3_interactions(args.input, prompt, image_size=args.size)
        args.output.write_bytes(data)
        print(f"Wrote NB3 normals -> {args.output} ({len(data)//1024} KB)")
    elif args.cmd == "depth":
        tail = (
            " For transparent surfaces like glass windows, ignore the glass and predict the depth of the scene behind them."
            if args.glass == "through"
            else " For transparent surfaces like glass, treat the glass as opaque and predict the depth of the glass surface itself, ignoring what is behind it."
        )
        data = call_nb3_interactions(args.input, DEPTH_PROMPT_BASE + tail, image_size=args.size)
        args.output.write_bytes(data)
        print(f"Wrote NB3 metric depth -> {args.output} ({len(data)//1024} KB)")
        if args.npy:
            orig_wh = Image.open(args.input).size
            d_m = decode_nb3_metric_depth(args.output, target_wh=orig_wh)
            np.save(args.npy, d_m)
            print(f"Decoded metric depth -> {args.npy} shape={d_m.shape} min={d_m.min():.2f}m med={np.median(d_m):.2f}m max={d_m.max():.2f}m")
    elif args.cmd == "segment":
        prompt = f"Segment {args.target} in distinct solid colors, all other pixels solid black (#000000). No gradients, no borders, just flat solid colors."
        data = call_nb3_interactions(args.input, prompt, image_size=args.size)
        args.output.write_bytes(data)
        print(f"Wrote NB3 segmentation -> {args.output} ({len(data)//1024} KB)")
    elif args.cmd == "cutout":
        prompt = (
            f"Segment and extract only {args.target} onto a transparent background. "
            "Keep the object at its original canvas position, scale, lighting, and fine edge detail. "
            "Remove all other objects and background."
        )
        data = call_nb3_generate_content(args.input, prompt, image_size=args.size, background="TRANSPARENT")
        args.output.write_bytes(data)
        print(f"Wrote NB3 RGBA cutout -> {args.output} ({len(data)//1024} KB)")
    elif args.cmd == "hard-mask":
        data = call_nb3_generate_content(args.base, args.prompt, image_size=args.size, mask_path=args.mask)
        args.output.write_bytes(data)
        print(f"Wrote NB3 hard-mask edit -> {args.output} ({len(data)//1024} KB)")


if __name__ == "__main__":
    main()
