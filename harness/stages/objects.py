"""Objects: things in the plate that are given a real shape, so light that moves (headlights, a torch) falls on them as
it would on the thing itself. The depth read sees a pole as a flat card at one distance; lit from the side it stays
evenly bright across its width, which no round post does.

First object kind: a post (utility pole): a tapered cylinder. Found in the picture, not drawn by hand:
  its two edges, row by row, are where the depth read steps from the post to what is behind it; a straight line is
  fitted to each edge (robustly), so the axis and the width at every height come from the photograph; its distance is
  the depth read's median on it; its radius is half the width at that distance.

usage: objects.py <scene_dir> post <x0,y0,x1,y1>      box (fractions of the frame) that contains the post and little else
  writes bundle.json["objects"] (axis top and foot in metres, radius at each), proxy/objects_check.jpg
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

sd = Path(sys.argv[1]); kind = sys.argv[2]; box = [float(v) for v in sys.argv[3].split(",")]
B = json.loads((sd / "bundle/bundle.json").read_text()); z = np.load(sd / "read/moge_raw.npz"); K = z["intrinsics"]
depth = z["depth"].astype(np.float32); ok = z["mask"].astype(bool) & np.isfinite(depth); H, W = depth.shape
x0, y0, x1, y1 = int(box[0] * W), int(box[1] * H), int(box[2] * W), int(box[3] * H)
plate = cv2.imread(str(sd / "plate/plate_hi.jpg")); plate = cv2.resize(plate, (W, H), interpolation=cv2.INTER_AREA)
# The post is the nearest thing in its box: everything within 1.2 m of the box's nearest depths.
dz = np.where(ok, depth, 1e6)[y0:y1, x0:x1]; near = np.percentile(dz[dz < 1e5], 5); on = (dz < near + 1.2)
on = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
rows = [(y, np.nonzero(on[y])[0]) for y in range(on.shape[0])]; rows = [(y, xs) for y, xs in rows if len(xs) > 6]
wid = np.array([xs[-1] - xs[0] for _, xs in rows]); keep = np.abs(wid - np.median(wid)) < 0.35 * np.median(wid)      # rows where something else (a bracket, a cable knot) widens it are left out
ys = np.array([y for y, _ in rows])[keep] + y0; le = np.array([xs[0] for _, xs in rows])[keep] + x0; re = np.array([xs[-1] + 1 for _, xs in rows])[keep] + x0


def line(y, x):
    """x = a + b y, fitted with outliers thrown out twice."""
    m = np.ones(len(y), bool)
    for _ in range(3):
        b, a = np.polyfit(y[m], x[m], 1); r = x - (a + b * y); m = np.abs(r) < max(1.5, 2 * np.std(r[m]))
    return a, b, float(np.sqrt(np.mean(r[m] ** 2)))

# Refine the edges on the photograph itself, at its full size (the depth read's edge is soft and four times coarser):
# the post is darker than what is behind it, so its left edge is the strongest step from light to dark near the depth
# read's edge and its right edge the strongest from dark to light, each placed to a fraction of a pixel. Positions are
# of the edge itself (a pixel's middle is at index + 0.5), in the depth read's pixels.
hi = cv2.imread(str(sd / "plate/plate_hi.jpg")); sc = hi.shape[1] / W
gh = cv2.Sobel(cv2.GaussianBlur(cv2.cvtColor(hi, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.6 * sc), cv2.CV_32F, 1, 0, ksize=3)
def refine(y, x, sign, r=6):
    out = []
    for yy, xx in zip(y, x):
        row = sign * gh[min(hi.shape[0] - 1, int((yy + 0.5) * sc))]; a = max(1, int((xx - r) * sc)); seg = row[a:int((xx + r) * sc)]; k = int(seg.argmax())
        k0 = min(max(k, 1), len(seg) - 2); den = seg[k0 - 1] - 2 * seg[k0] + seg[k0 + 1]; sub = 0.5 * (seg[k0 - 1] - seg[k0 + 1]) / den if abs(den) > 1e-6 else 0.0
        out.append((a + k0 + float(np.clip(sub, -1, 1)) + 0.5) / sc)
    return np.array(out, np.float32)
ysc = ys + 0.5
(al, bl, el), (ar, br, er) = line(ysc, refine(ys, le, -1)), line(ysc, refine(ys, re, 1))
zmed = float(np.median(depth[y0:y1, x0:x1][on])); fx, fy, cx, cy = K[0, 0] * W, K[1, 1] * H, K[0, 2] * W, K[1, 2] * H
top_y, foot_y = float(ys.min()), float(ys.max())
def at(y):
    xl, xr = al + bl * y, ar + br * y; xc = (xl + xr) / 2; rad = (xr - xl) / 2 / fx * zmed
    zc = zmed + float(rad)                                             # the axis is one radius behind the seen front, on the same line of sight
    return [float((xc - cx) / fx * zc), float(-(y - cy) / fy * zc), zc], float(rad), float(xl), float(xr)
(pt, rt, xlt, xrt), (pf, rf, xlf, xrf) = at(top_y), at(foot_y)
obj = {"kind": "post", "section": "round", "top_m": [round(v, 3) for v in pt], "foot_m": [round(v, 3) for v in pf], "radius_top_m": round(rt, 4), "radius_foot_m": round(rf, 4),
       "edge_fit_px": [round(el, 2), round(er, 2)], "rows_used": int(keep.sum()), "depth_m": round(zmed, 2), "width_px_top_foot": [round(xrt - xlt, 1), round(xrf - xlf, 1)],
       "reaches_frame": [bool(y0 + rows[0][0] <= 2), bool(y0 + rows[-1][0] >= H - 3)],
       "edge_l": [round(float(al), 3), round(float(bl), 6)], "edge_r": [round(float(ar), 3), round(float(br), 6)],
       "y_range": [round(top_y, 2), round(foot_y, 2)], "ref_size": [W, H]}
B["objects"] = [o for o in B.get("objects", []) if o.get("kind") != "post"] + [obj]; (sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1))
chk = plate.copy()
for (xa, ya, xb, yb) in ((xlt, top_y, xlf, foot_y), (xrt, top_y, xrf, foot_y)): cv2.line(chk, (int(round(xa)), int(ya)), (int(round(xb)), int(yb)), (0, 255, 255), 1)
crop = chk[max(0, int(top_y) - 20):int(foot_y) + 20, max(0, int(min(xlt, xlf)) - 120):int(max(xrt, xrf)) + 120]
cv2.imwrite(str(sd / "proxy/objects_check.jpg"), np.hstack([crop[:crop.shape[0] // 2], crop[crop.shape[0] // 2:crop.shape[0] // 2 * 2]]), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("RESULT", json.dumps(obj))
