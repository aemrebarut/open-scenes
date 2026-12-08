"""Turn rendered event passes into light layers for the bundle, by ratio relighting (see wiki/proxy.md).
usage: event_layers.py <scene_dir> <proxy_tag> <event> [gain=1.0]
  reads proxy/<tag>/<event>_<i>.npy, pass_sky.npy, bundle/base.jpg, score/relight.json (k from the wall lamp)
  writes bundle/event_<event>.jpg (the keys in one atlas, a grid 4 wide, gamma 2 like the other light layers), updates bundle.json
"""
import json, sys
from pathlib import Path
import numpy as np, cv2
from scipy.ndimage import median_filter
sd, tag, event = Path(sys.argv[1]), sys.argv[2], sys.argv[3]; gain = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; P = sd / "proxy" / tag
lin = lambda p: (lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4))(cv2.imread(str(p)).astype(np.float32)[..., ::-1] / 255)
sky = np.load(P / "pass_sky.npy"); h, w = sky.shape[:2]; base = cv2.resize(lin(sd / "bundle/base.jpg"), (w, h), interpolation=cv2.INTER_AREA)

# If a flat overcast/dusk zero-lights albedo plate exists (plate/helpers/albedo_dusk_hi.jpg or albedo_dusk.jpg),
# use it as the true diffuse surface reflectance base so dark night areas (e.g. shadows, dark stucco, foliage)
# never amplify 8-bit black-crush JPEG noise under dynamic lights!
albedo_p = sd / "plate/helpers/albedo_dusk_hi.jpg"
if not albedo_p.exists():
    albedo_p = sd / "plate/helpers/albedo_dusk.jpg"
use_dusk_albedo = albedo_p.exists()
if use_dusk_albedo:
    dusk = cv2.resize(lin(albedo_p), (w, h), interpolation=cv2.INTER_AREA)
    # Sub-pixel align dusk albedo to plate so foliage/curb/wall silhouettes lock cleanly
    pl_s = cv2.resize(cv2.imread(str(sd / "plate/plate.jpg")), (w, h), interpolation=cv2.INTER_AREA)
    dk_s = cv2.resize(cv2.imread(str(albedo_p)), (w, h), interpolation=cv2.INTER_AREA)
    gl = lambda im: cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255, (0, 0), 2), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(gl(pl_s), gl(dk_s))
    if resp > 0.12 and abs(dx) < 6.0 and abs(dy) < 6.0:
        dusk = cv2.warpAffine(dusk, np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], np.float32), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # Normalize overcast dusk brightness to physical diffuse reflectance scale (~0.35 median gray albedo)
    # while keeping subtle warm-white neutral balance so headlights impart their own color naturally.
    med_sky = float(np.median(sky[sky.max(-1) > 0.02])) if (sky.max(-1) > 0.02).any() else 0.12
    med_dusk = float(np.median(dusk[dusk.max(-1) > 0.02])) if (dusk.max(-1) > 0.02).any() else 0.10
    relight_base = dusk * (med_sky / max(med_dusk, 1e-3)) * 0.38
else:
    relight_base = base

relight_p = sd / "score/relight.json"
if use_dusk_albedo:
    # Direct physical gain calibrated to the normalized overcast albedo plate (independent of dark-night wall_k!)
    k = 0.55 * gain
elif relight_p.exists():
    k = float(np.mean(json.loads(relight_p.read_text())["wall"]["k"])) * gain
else:
    lw = cv2.resize((cv2.imread(str(sd / "bundle/light_wall.jpg")).astype(np.float32)[..., ::-1] / 255) ** 2.0, (w, h), interpolation=cv2.INTER_AREA)
    pw = np.load(P / "pass_wall.npy") / np.maximum(sky, 1e-4)
    pr = base * pw
    sel = lw.max(-1) > 0.004
    ks = [float((lw[..., c][sel] * pr[..., c][sel]).sum() / max((pr[..., c][sel] ** 2).sum(), 1e-9)) for c in range(3)] if sel.any() else [1.0, 1.0, 1.0]
    k = float(np.mean(ks)) * gain
# Depth-aware bilateral smooth prevents bright foreground objects (pole, plant, wall corners) from bleeding halos across
# depth silhouettes onto background surfaces, while suppressing Monte Carlo noise and MoGe depth-mesh spikes.
dep_p = sd / "bundle/depth.png"
dep = cv2.resize(cv2.imread(str(dep_p), 0).astype(np.float32) / 255.0, (w, h), interpolation=cv2.INTER_LINEAR) if dep_p.exists() else None
def sm(x, sig_s=1.2, sig_d=0.045):
    if dep is None: return cv2.GaussianBlur(x, (0, 0), sig_s)
    out = np.zeros_like(x, np.float32); wsum = np.zeros((h, w, 1), np.float32)
    rad = 3 if sig_s > 1.5 else 2
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            ws = np.exp(-(dx * dx + dy * dy) / (2.0 * sig_s * sig_s))
            sd_ = np.roll(np.roll(dep, -dy, axis=0), -dx, axis=1)
            sx_ = np.roll(np.roll(x, -dy, axis=0), -dx, axis=1)
            wd = np.exp(-((sd_ - dep) / sig_d) ** 2)[..., None] * ws
            out += sx_ * wd; wsum += wd
    return out / np.maximum(wsum, 1e-6)
ss = np.maximum(sm(sky, 1.8 if use_dusk_albedo else 1.2, 0.055 if use_dusk_albedo else 0.045), 1.8e-2 if use_dusk_albedo else 4e-3)
files = sorted(P.glob(f"{event}_*.npy"), key=lambda f: int(f.stem.split("_")[-1])); tiles = []
for f in files:
    raw = np.load(f)
    if use_dusk_albedo:
        # Remove isolated 1-2 px MoGe grazing mesh holes/spikes around foliage silhouettes before ratio division
        raw_s = sm(raw, 2.0, 0.055)
        ratio = raw_s / ss
        med = median_filter(ratio.astype(np.float32), size=(9, 9, 1))
        ratio = np.minimum(ratio, med * 1.45 + 0.18)
        ratio = cv2.GaussianBlur(ratio, (0, 0), 1.4)
        layer = relight_base * ratio * k
    else:
        ratio = sm(raw) / ss
        med = median_filter(ratio.astype(np.float32), size=(7, 7, 1))
        ratio = np.minimum(ratio, med * 1.85 + 0.35)
        layer = relight_base * ratio * k
    tiles.append(np.clip(layer, 0, 1) ** 0.5)
cols = 4; rows = -(-len(tiles) // cols); blank = np.zeros_like(tiles[0])       # a grid, so no side passes a GPU's 8192 px texture limit
atlas = np.vstack([np.hstack([(tiles + [blank] * (rows * cols - len(tiles)))[r * cols + c] for c in range(cols)]) for r in range(rows)]); cv2.imwrite(str(sd / f"bundle/event_{event}.jpg"), (atlas * 255 + 0.5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
b = json.loads((sd / "bundle/bundle.json").read_text()); b.setdefault("events", {}).setdefault(event, {}).update({"id": event, "kind": "light_atlas", "file": f"event_{event}.jpg", "keys": len(files), "cols": cols, "rows": rows, "size": [w, h], "k": round(k, 4)})
(sd / "bundle/bundle.json").write_text(json.dumps(b, indent=1)); print(json.dumps({"event": event, "keys": len(files), "k": round(k, 4), "peak": round(float(max(t.max() for t in tiles)) ** 2, 3), "mean": round(float(np.mean([t.mean() for t in tiles])) ** 2, 4)}))
# A preview: the plate with each key added.
plate = base + sum(cv2.resize((cv2.imread(str(sd / f"bundle/light_{n}.jpg")).astype(np.float32)[..., ::-1] / 255) ** 2, (w, h)) for n in ("wall", "far"))
srgb = lambda l: np.where(np.clip(l, 0, 1) <= 0.0031308, np.clip(l, 0, 1) * 12.92, 1.055 * np.clip(l, 0, 1) ** (1 / 2.4) - 0.055)
pick = [tiles[i] ** 2 for i in (0, len(tiles) // 2, len(tiles) - 1)]
cv2.imwrite(str(P / f"{event}_preview.jpg"), (np.hstack([cv2.resize(srgb(plate + t), (w * 2 // 3, h * 2 // 3)) for t in pick]) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 86])
