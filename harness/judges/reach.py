"""How far does a lamp's light really reach? The measured lamp layer stops a few metres from the lamp; the light render
says the lamp also lights the houses opposite and the near ground at a few percent. One of them is wrong, and the plate
can say which: the lamp is orange and the sky is blue, so where the lamp reaches, a white surface is warmer.

On the snow-covered ground (white, facing up), outside the measured layer, compare the red/blue ratio of what the split
calls "no lamp" (base) with the share of lamp light the render predicts there. If the ratio climbs with the predicted
share, the lamp's light is in the base and the split cut it short.

usage: reach.py <scene_dir> <proxy_tag>    writes score/reach.json
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

sd = Path(sys.argv[1]); P = sd / "proxy" / sys.argv[2]
lin = lambda p: (lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4))(cv2.imread(str(p)).astype(np.float32)[..., ::-1] / 255)
sky = np.load(P / "pass_sky.npy"); h, w = sky.shape[:2]; small = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
# If stages/extend_lights.py has run, the places and the predicted share are taken from the layers as they were before
# it (bundle/before_reach), and the colour from the lamp-free picture as it is now: the same ground, before and after.
old = sd / "bundle/before_reach"; first = old if (old / "base.jpg").exists() else sd / "bundle"
base0 = small(lin(first / "base.jpg")); base = small(lin(sd / "bundle/base.jpg")); meas = small((cv2.imread(str(first / "light_wall.jpg")).astype(np.float32)[..., ::-1] / 255) ** 2.0)
k = np.array(json.loads((sd / "bundle/bundle.json").read_text()).get("reach", {}).get("wall", {}).get("k") or json.loads((sd / "score/relight.json").read_text())["wall"]["k"])
pred = base0 * np.load(P / "pass_wall.npy") / np.maximum(sky, 1e-4) * k
z = np.load(sd / "read/moge_raw.npz"); N = cv2.resize(z["normal"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); ok = cv2.resize(z["mask"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
blur = lambda x: cv2.GaussianBlur(x, (0, 0), 4)
b, p, m, b0 = blur(base), blur(pred), blur(meas), blur(base0); lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
ground = ok & (np.abs(N[..., 1]) > 0.85) & (m.max(-1) < 0.004) & (lum(b0) > np.percentile(lum(b0)[ok], 30))      # white snow, not the dark wheel tracks' shadows
share = lum(p)[ground] / np.maximum(lum(b0)[ground], 1e-4); rb = b[..., 0][ground] / np.maximum(b[..., 2][ground], 1e-4)
edges = np.quantile(share, np.linspace(0, 1, 7)); rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (share >= lo) & (share <= hi); rows.append({"predicted_share": round(float(np.median(share[s])), 3), "red_over_blue": round(float(np.median(rb[s])), 3), "pixels": int(s.sum())})
out = {"judge": "reach", "tag": sys.argv[2], "ground_pixels": int(ground.sum()), "corr_share_vs_red_over_blue": round(float(np.corrcoef(share, np.log(rb))[0, 1]), 3), "bins": rows,
       "lamp_red_over_blue": round(float(k[0] / k[2] * 1.0), 2)}
(sd / "score/reach.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
