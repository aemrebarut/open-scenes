"""Relight judge: can the proxy predict a light we have measured?

The proxy is rendered once per light with plain grey surfaces. Albedo and shading cancel in a ratio, so

    predicted light layer = base * pass_light / pass_sky * k        (k: one number per colour channel, fitted)

where base is the plate without its lamps (so: albedo * sky light). The wall lantern's layer was measured from a
lamp-off helper, so prediction and measurement can be compared. If they agree, the same ratio gives the layer for
any light the plate never had (a window, headlights, a torch).

usage: relight.py <scene_dir> [tag=v0]    writes proxy/<tag>/relight_sheet.jpg, score/relight.json
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

sd = Path(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else "v0"; P = sd / "proxy" / tag
lin = lambda p: (lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4))(cv2.imread(str(p)).astype(np.float32)[..., ::-1] / 255)
srgb = lambda l: np.where(np.clip(l, 0, 1) <= 0.0031308, np.clip(l, 0, 1) * 12.92, 1.055 * np.clip(l, 0, 1) ** (1 / 2.4) - 0.055)
sky = np.load(P / "pass_sky.npy"); h, w = sky.shape[:2]; small = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
base = small(lin(sd / "bundle/base.jpg")); out = {"judge": "relight", "tag": tag}; tiles = []
depth = small(cv2.imread(str(sd / "bundle/depth.png"), 0).astype(np.float32) / 255); surface = depth > 0.02
for name in ("wall", "far"):
    meas = small((cv2.imread(str(sd / f"bundle/light_{name}.jpg")).astype(np.float32)[..., ::-1] / 255) ** 2.0)
    ratio = np.load(P / f"pass_{name}.npy") / np.maximum(sky, 1e-4); pred = base * ratio
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 3)
    m, p = blur(meas), blur(pred); sel = surface & (m.max(-1) > 0.004)      # only where the measurement exists: the split cuts a light's dim tail, the render does not
    k = np.array([float((m[..., c][sel] * p[..., c][sel]).sum() / max((p[..., c][sel] ** 2).sum(), 1e-9)) for c in range(3)]); p = p * k
    lm, lp = np.log(m.sum(-1)[sel] + 0.003), np.log(p.sum(-1)[sel] + 0.003)
    out[name] = {"k": [round(float(v), 4) for v in k], "log_corr": round(float(np.corrcoef(lm, lp)[0, 1]), 3),
                 "rel_err_median": round(float(np.median(np.abs(p.sum(-1)[sel] - m.sum(-1)[sel]) / (m.sum(-1)[sel] + 0.01))), 3),
                 "energy_ratio": round(float(p[sel].sum() / max(m[sel].sum(), 1e-9)), 3),
                 # Light the render puts on surfaces where the measured layer has none (through walls the depth mesh
                 # does not have, round corners): as a share of the light it puts where there should be some.
                 "leak_ratio": round(float(p[surface & ~sel].sum() / max(p[sel].sum(), 1e-9)), 3),
                 # The part of that which the measurement could have seen: predicted well above the level at which
                 # the measured layer is cut off (0.004), yet measured as nothing. The rest is the dim tail of a real
                 # light, which the split throws away and the render rightly keeps.
                 "leak_seen_ratio": round(float(p[surface & ~sel & (p.max(-1) > 0.012)].sum() / max(p[sel].sum(), 1e-9)), 3),
                 "leak_seen_area": round(float((surface & ~sel & (p.max(-1) > 0.012)).mean()), 4)}
    lk = np.where((surface & ~sel)[..., None], p, 0)
    tiles.append(np.hstack([srgb(meas * 3), srgb(pred * k * 3), srgb(lk * 12)]))   # measured, predicted, predicted where nothing was measured (4x brighter)
out["score"] = round(1 - out["wall"]["log_corr"] + 0.5 * min(out["wall"]["leak_ratio"], 2.0), 3)
cv2.imwrite(str(P / "relight_sheet.jpg"), (np.vstack(tiles) * 255).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
(sd / "score").mkdir(exist_ok=True); (sd / "score/relight.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
