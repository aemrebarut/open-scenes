"""The wind in the street: air blown through the scene's own geometry, so snow and fog can follow a flow that goes
around the buildings instead of one direction everywhere.

The street is voxelised from the depth read: a cell is solid when it lies behind the surface the camera sees along
its ray (to a wall's thickness), and the picture's edges are extended outward. A fluid solver (semi-Lagrangian
advection, pressure projection; "stable fluids") blows a steady wind in from the upwind faces until the flow has
settled, then averages it. What comes out, per 0.5 m cell:
  the mean wind as a multiple of the open-air wind (so one field serves every wind speed)
  how gusty the air is there (turbulence from the simulated unsteadiness and from shear), as a fraction of that wind

usage: wind.py <scene_dir> [dir_x=0.94] [dir_z=-0.34]      (on the worker; needs torch)
  writes bundle/wind.png (velocity slices left, gustiness right) and bundle.json["wind"]
"""
import json, sys
from pathlib import Path
import numpy as np, cv2, torch
import torch.nn.functional as Fn

sd = Path(sys.argv[1]); dx_, dz_ = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.94, -0.34)
B = json.loads((sd / "bundle/bundle.json").read_text()); z = np.load(sd / "read/moge_raw.npz"); dev = "cuda" if torch.cuda.is_available() else "cpu"
K = z["intrinsics"]; depth = z["depth"].astype(np.float32); ok = z["mask"].astype(bool) & np.isfinite(depth)
P = z["points"].astype(np.float32) * np.array([1, -1, 1], np.float32); Nn = z["normal"].astype(np.float32)

# Ground height under the camera: the lowest flat surfaces near it.
flat = ok & (np.abs(Nn[..., 1]) > 0.9) & (P[..., 2] < 25); ground = float(np.percentile(P[..., 1][flat], 20)) if flat.sum() > 1000 else -1.6
h = 0.5; X, Y, Zn = 96, 36, 128; org = np.array([-24.0, ground - 1.0, 0.0], np.float32)       # cell (i, j, k) centre = org + (i + .5, j + .5, k + .5) * h
gx, gy, gz = np.meshgrid(*(np.arange(n, dtype=np.float32) + 0.5 for n in (X, Y, Zn)), indexing="ij")
C = np.stack([gx, gy, gz], -1) * h + org
u = np.clip(K[0, 0] * C[..., 0] / np.maximum(C[..., 2], 0.1) + K[0, 2], 0, 0.999); v = np.clip(-K[1, 1] * C[..., 1] / np.maximum(C[..., 2], 0.1) + K[1, 2], 0, 0.999)
H, W = depth.shape; iu, iv = (u * W).astype(int), (v * H).astype(int); zs = np.where(ok[iv, iu], depth[iv, iu], 1e6)
THICK = 10.0                                                                                  # a house is about this deep
solid = (C[..., 2] > zs + 0.3) & (C[..., 2] < zs + 0.3 + THICK) | (C[..., 1] < ground)
solid = torch.tensor(solid, device=dev); fluid = (~solid).float()

# Open-air wind: logarithmic with height above the ground, 1 at 6 m.
hgt = np.clip(C[..., 1] - ground, 0.05, None); prof = np.clip(np.log(hgt / 0.05) / np.log(6 / 0.05), 0, 1.4).astype(np.float32)
d = np.array([dx_, 0, dz_], np.float32); d /= np.linalg.norm(d); UREF = 1.5
inflow = torch.tensor(prof[None] * d[:, None, None, None] * UREF, device=dev)
vel = inflow.clone() * fluid; pr = torch.zeros(X, Y, Zn, device=dev)
edge = torch.zeros(X, Y, Zn, dtype=torch.bool, device=dev)                                    # the upwind faces, where the open-air wind is imposed
if d[0] > 0: edge[:2] = True
if d[0] < 0: edge[-2:] = True
if d[2] > 0: edge[:, :, :2] = True
if d[2] < 0: edge[:, :, -2:] = True
edge[:, -2:] = True                                                                           # and the lid: open air above the roofs
idx = torch.stack(torch.meshgrid(torch.arange(X, device=dev), torch.arange(Y, device=dev), torch.arange(Zn, device=dev), indexing="ij")).float()
size = torch.tensor([X, Y, Zn], device=dev).float()


def sample(f, pos):
    """f: (C, X, Y, Z) at positions pos (3, X, Y, Z) in cells."""
    g = (pos + 0.5) / size[:, None, None, None] * 2 - 1
    return Fn.grid_sample(f[None].permute(0, 1, 4, 3, 2), g.permute(1, 2, 3, 0)[None], mode="bilinear", padding_mode="border", align_corners=False)[0]


def shift(a, ax, n):
    """a moved by n cells along ax, the border repeated (so the open faces let air out freely)."""
    idxs = torch.clamp(torch.arange(a.shape[ax], device=dev) - n, 0, a.shape[ax] - 1); return a.index_select(ax, idxs)


dt = 0.15; steps, keep = 1100, 500; acc = torch.zeros_like(vel); acc2 = torch.zeros(X, Y, Zn, device=dev)
with torch.no_grad():
    for it in range(steps):
        vel = sample(vel, idx - vel * dt / h)                                                 # carry the wind along itself
        vel = torch.where(edge[None], inflow, vel) * fluid
        # Make it incompressible, with nothing flowing through walls. Component c lives on the +c face of its cell.
        open_face = [fluid * shift(fluid, a, -1) for a in range(3)]                           # face between a cell and its +neighbour: open if both are air
        vel = torch.stack([vel[a] * open_face[a] for a in range(3)])
        div = sum(vel[a] - shift(vel[a], a, 1) * shift(open_face[a], a, 1) for a in range(3)) / h
        for _ in range(50):
            s = sum(shift(pr, a, -1) * open_face[a] + pr * (1 - open_face[a]) + shift(pr, a, 1) * shift(open_face[a], a, 1) + pr * (1 - shift(open_face[a], a, 1)) for a in range(3))
            pr = (s - div * h * h) / 6 * fluid
        vel = torch.stack([(vel[a] - (shift(pr, a, -1) - pr) / h) * open_face[a] for a in range(3)])
        if it >= steps - keep: acc += vel; acc2 += (vel ** 2).sum(0)
    mean = acc / keep; var = torch.clamp(acc2 / keep - (mean ** 2).sum(0), min=0)
    # Gustiness: what the run itself showed, plus what shear makes below the grid (mixing length 1 m).
    grads = sum(((shift(mean[c], a, -1) - shift(mean[c], a, 1)) / (2 * h)) ** 2 for c in range(3) for a in range(3)).sqrt()
    gust = torch.sqrt(var / 3 + (0.35 * grads * 1.0) ** 2) * fluid
    div_left = float((sum(mean[a] - shift(mean[a], a, 1) for a in range(3)).abs() * fluid).mean() / h)

mean, gust, sol = (mean / UREF).cpu().numpy(), (gust / UREF).cpu().numpy(), solid.cpu().numpy()
# The picture's edges were extended into endless walls, which squeezes the air into faster jets than a real street
# with gaps would have: speeds are eased toward a ceiling of 1.7 times the open-air wind.
sp_ = np.linalg.norm(mean, axis=0); mean = mean * (1.7 * np.tanh(sp_ / 1.7) / np.maximum(sp_, 1e-6))
# Inside walls there is no wind, but a lookup that straddles a wall must not see a jump: the air's wind is spread a
# few cells into the solids (each pass, a solid cell takes the mean of its neighbours that already have a value).
have = ~sol; filled = mean.copy()
for _ in range(8):
    acc_ = np.zeros_like(filled); cnt = np.zeros(sol.shape, np.float32)
    for ax in range(3):
        for sgn in (1, -1):
            acc_ += np.roll(filled * have, sgn, axis=ax + 1); cnt += np.roll(have, sgn, axis=ax)
    new_ = (~have) & (cnt > 0); filled[:, new_] = (acc_ / np.maximum(cnt, 1))[:, new_]; have = have | new_
rgb = np.clip(filled / 4 + 0.5, 0, 1).transpose(1, 2, 3, 0)                     # -2 .. 2 times the open-air wind
cols = 6; rows = int(np.ceil(Y / cols)); atlas = np.zeros((rows * Zn, cols * X * 2, 3), np.float32)
for j in range(Y):
    r, c = divmod(j, cols)
    atlas[r * Zn:(r + 1) * Zn, c * X:(c + 1) * X] = rgb[:, j].transpose(1, 0, 2)              # each tile: x across, z down
    atlas[r * Zn:(r + 1) * Zn, cols * X + c * X:cols * X + (c + 1) * X] = np.where(sol[:, j], 1.0, np.clip(gust[:, j], 0, 0.98)).T[..., None]   # 1 = solid
cv2.imwrite(str(sd / "bundle/wind.png"), (atlas[..., ::-1] * 255 + 0.5).astype(np.uint8))
speed = np.linalg.norm(mean, axis=0)[~sol]
info = {"file": "wind.png", "dims": [X, Y, Zn], "cell_m": h, "origin_m": [round(float(v), 3) for v in org], "cols": cols, "rows": rows, "dir": [round(float(v), 3) for v in d],
        "ground_m": round(ground, 2), "solid_share": round(float(sol.mean()), 3), "speed_median": round(float(np.median(speed)), 3), "speed_p95": round(float(np.percentile(speed, 95)), 3),
        "still_share": round(float((speed < 0.2).mean()), 3), "gust_median": round(float(np.median(gust[~sol])), 3), "divergence_left": round(div_left, 4)}
B["wind"] = info; (sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1)); print("RESULT", json.dumps(info))
# A picture to check by eye: the wind 1.5 m above the ground, seen from above (camera at the bottom, looking up the page).
j = int((ground + 1.5 - org[1]) / h); sp = np.linalg.norm(mean[:, :, j], axis=0); img = np.dstack([np.clip(sp / 1.6, 0, 1) * 255] * 3).astype(np.uint8); img[sol[:, j]] = (60, 40, 30)
img = cv2.resize(img.transpose(1, 0, 2)[::-1], (X * 8, Zn * 8), interpolation=cv2.INTER_NEAREST)
for i in range(2, X, 4):
    for k in range(2, Zn, 4):
        if not sol[i, j, k]:
            a = (i * 8 + 4, (Zn - 1 - k) * 8 + 4); b = (int(a[0] + mean[0, i, j, k] * 22), int(a[1] - mean[2, i, j, k] * 22)); cv2.arrowedLine(img, a, b, (80, 220, 255), 1, tipLength=0.3)
cv2.imwrite(str(sd / "proxy/wind_plan.jpg"), img)
