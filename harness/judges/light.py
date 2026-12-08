"""Rendered proxy passes against the plate's own light layers. Each rendered pass is scaled by one number (per
channel) to best match its plate layer, then shown beside it; the last row is the plate against the sum.
usage: proxy_compare.py <scene_dir> [tag]   -> <scene_dir>/proxy/<tag>/compare_v0.jpg and the fitted gains"""
import sys, json
from pathlib import Path
import numpy as np, cv2
sd = Path(sys.argv[1]); P = sd / "proxy" / (sys.argv[2] if len(sys.argv) > 2 else "v0"); G = 2.0
lin = lambda p: (lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4))(cv2.imread(str(p)).astype(np.float32)[..., ::-1] / 255)
srgb = lambda l: (lambda l: np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055))(np.clip(l, 0, 1))
r = {k: np.load(P / f"pass_{k}.npy") for k in ("wall", "far", "sky")}
h, w = r["wall"].shape[:2]; sm = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
plate = {"wall": sm((cv2.imread(str(sd / "bundle/light_wall.jpg")).astype(np.float32)[..., ::-1] / 255) ** G),
         "far": sm((cv2.imread(str(sd / "bundle/light_far.jpg")).astype(np.float32)[..., ::-1] / 255) ** G), "sky": sm(lin(sd / "bundle/base.jpg"))}
full = sm(lin(sd / "plate/plate.jpg")); gains = {}; fit = {}
for k in r:
    a, b = r[k].reshape(-1, 3), plate[k].reshape(-1, 3)
    gains[k] = [round(float((a[:, c] * b[:, c]).sum() / max((a[:, c] ** 2).sum(), 1e-9)), 4) for c in range(3)]   # least squares
    fit[k] = r[k] * np.array(gains[k], np.float32)
    lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    gains[k + "_corr"] = round(float(np.corrcoef(cv2.GaussianBlur(lum(fit[k]), (0, 0), 3).ravel(), cv2.GaussianBlur(lum(plate[k]), (0, 0), 3).ravel())[0, 1]), 3)
t = lambda x, boost=1: (srgb(x * boost) * 255).astype(np.uint8)[..., ::-1]
lab = lambda im, s: cv2.putText(im.copy(), s, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
rows = [np.hstack([lab(t(plate[k], b), f"plate: {k}"), lab(t(fit[k], b), f"rendered: {k}")]) for k, b in (("wall", 3), ("far", 3), ("sky", 1))]
rows.append(np.hstack([lab(t(full), "plate"), lab(t(fit["wall"] + fit["far"] + fit["sky"]), "rendered sum (grey surfaces)")]))
cv2.imwrite(str(P / "compare_v0.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print(json.dumps(gains))
