"""Novel views of the MoGe point cloud via numpy z-buffer splat, then a contact sheet."""
import sys, math
from pathlib import Path
import numpy as np, cv2

img_path, out = Path(sys.argv[1]), Path(sys.argv[2])
z = np.load(out / "moge_raw.npz")
pts, depth, mask, K = z["points"], z["depth"], z["mask"], z["intrinsics"]
bgr = cv2.imread(str(img_path)); H, W = bgr.shape[:2]
valid = mask & np.isfinite(depth) & (depth > 0)
P = pts[valid].astype(np.float64); C = bgr[valid]
RW, RH = 1200, round(1200 * H / W)
fx, fy, cx, cy = K[0, 0] * RW, K[1, 1] * RH, K[0, 2] * RW, K[1, 2] * RH
BG = np.array([70, 0, 70], np.uint8)  # holes = dim magenta (BGR), distinct from the dark scene

def render(cam, pitch_down_deg=0.0, splat=2):
    """OpenCV coords: x right, y down, z forward. cam = camera centre in source-camera frame."""
    a = math.radians(pitch_down_deg)
    # world->cam rotation for a camera pitched down by a (forward axis tilts toward +y)
    R = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Q = (P - np.asarray(cam, float)) @ R.T
    ok = Q[:, 2] > 0.05
    Q, col = Q[ok], C[ok]
    u = np.round(fx * Q[:, 0] / Q[:, 2] + cx).astype(np.int64)
    v = np.round(fy * Q[:, 1] / Q[:, 2] + cy).astype(np.int64)
    img = np.empty((RH, RW, 3), np.uint8); img[:] = BG
    zbuf = np.full(RH * RW, np.inf)
    hit = np.zeros(RH * RW, bool)
    flat = img.reshape(-1, 3)
    for du in range(splat):
        for dv in range(splat):
            uu, vv = u + du, v + dv
            m = (uu >= 0) & (uu < RW) & (vv >= 0) & (vv < RH)
            idx = vv[m] * RW + uu[m]; zz = Q[m, 2]; cc = col[m]
            order = np.argsort(-zz)            # far first, near written last wins
            idx, zz, cc = idx[order], zz[order], cc[order]
            nearer = zz < zbuf[idx]            # compare against previous passes
            idx, zz, cc = idx[nearer], zz[nearer], cc[nearer]
            zbuf[idx] = zz; flat[idx] = cc; hit[idx] = True
    return img, float(hit.mean())

views = {"view_left_0.5m": ((-0.5, 0, 0), 0), "view_right_0.5m": ((0.5, 0, 0), 0), "view_up_1m_pitch8": ((0, -1.0, 0), 8)}
cov = {}
for name, (cam, pitch) in views.items():
    im, cov[name] = render(cam, pitch)
    cv2.imwrite(str(out / f"{name}.png"), im)
ref, cov["reproject_original_pose"] = render((0, 0, 0), 0)
print("coverage (fraction of pixels hit):", cov)
import json; (out / "views_coverage.json").write_text(json.dumps(cov, indent=1))

# ---- contact sheet ----
def tile(path, label, w):
    im = cv2.imread(str(path)) if not isinstance(path, np.ndarray) else path
    h = round(w * im.shape[0] / im.shape[1])
    im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    cell = np.full((h + 34, w, 3), 16, np.uint8); cell[34:] = im
    cv2.putText(cell, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return cell

SW, G = 2400, 12
rows = [[(img_path, "original 2048x1364"), (out / "moge_depth.png", "MoGe-2 depth (turbo, inverse; black = masked)"),
         (out / "moge_normal.png", "MoGe-2 normals")],
        [(out / "moge_mask.png", "MoGe-2 validity mask")] +
        ([(out / "depthpro_depth.png", "Depth Pro depth (turbo, inverse)")] if (out / "depthpro_depth.png").exists() else []) +
        [(ref, "MoGe points re-splatted at original pose (sanity)")],
        [(out / "view_left_0.5m.png", "novel: camera 0.5 m left"), (out / "view_right_0.5m.png", "novel: camera 0.5 m right"),
         (out / "view_up_1m_pitch8.png", "novel: camera 1 m up, pitched 8 deg down")]]
strips = []
for r in rows:
    w = (SW - G * 4) // 3
    cells = [tile(p, l, w) for p, l in r]
    hh = max(c.shape[0] for c in cells)
    strip = np.full((hh + G, SW, 3), 16, np.uint8)
    for i, c in enumerate(cells):
        x0 = G + i * (w + G); strip[G:G + c.shape[0], x0:x0 + w] = c
    strips.append(strip)
sheet = np.vstack(strips + [np.full((G, SW, 3), 16, np.uint8)])
cv2.imwrite(str(out / "contact_sheet.png"), sheet)
print("sheet", sheet.shape)
