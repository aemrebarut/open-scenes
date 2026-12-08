"""The street as modelled geometry: ground, walls, roofs and poles fitted to the depth read, each a closed solid.

The depth read is a shell: what the camera sees, one side only, with nothing behind it and nothing outside the frame.
Light leaks round it, wind cannot be solved on it without inventing walls, and its depth has soft edges. A house is
simpler than that: flat walls standing on flat ground under a roof. This stage finds those planes in the depth read
and builds solids from them.

  up        the direction walls stand in: the ground's normal (the camera may be tilted)
  ground    one plane through the low, upward-facing points
  walls     planes that are vertical: found as peaks in (direction, distance) over all vertical points, each cut into
            the stretches where it is actually seen, from the ground to where its points stop (the eave)
  solids    each wall stretch becomes a slab: the wall face and DEEP metres of house behind it. Two faces of one
            house overlap into its body. A slab never reaches into air the camera sees through.
  roofs     tilted planes above the walls, as thin slabs
  poles     thin vertical things standing free

usage: model_street.py <scene_dir>        (the worker)
  writes proxy/model/model.json (the solids, in metres, camera space: x right, y up, z forward), proxy/model/solid.npz
  (the same as a grid of 0.25 m cells), proxy/model/check.jpg (plan view; model depth against the depth read)
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

sd = Path(sys.argv[1]); out = sd / "proxy/model"; out.mkdir(parents=True, exist_ok=True)
z = np.load(sd / "read/moge_raw.npz"); K = z["intrinsics"]
P = z["points"].astype(np.float32) * np.array([1, -1, 1], np.float32); Nn = z["normal"].astype(np.float32) * np.array([1, -1, 1], np.float32)
ok = z["mask"].astype(bool) & np.isfinite(P).all(-1) & (P[..., 2] < 70); H, W = ok.shape
ST = 3; Ps, Ns, oks = P[::ST, ::ST], Nn[::ST, ::ST], ok[::ST, ::ST]; p, n = Ps[oks], Ns[oks]
# The depth read's normals point either way; turn them all toward the camera.
n = n * np.sign(-(n * p).sum(-1, keepdims=True) + 1e-9)
DEEP = 8.0

# ---- up and ground
low = p[:, 1] < np.percentile(p[:, 1], 35); upish = low & (n[:, 1] > 0.8)
up = n[upish].mean(0); up /= np.linalg.norm(up)
for _ in range(3):                                                                   # refit: plane through the points close to it
    hgt = p @ up; g0 = np.median(hgt[upish]); near = upish & (np.abs(hgt - g0) < 0.25)
    c = p[near].mean(0); _, _, vt = np.linalg.svd(p[near][::20] - c, full_matrices=False); up = vt[2] * np.sign(vt[2][1]); upish = (n @ up > 0.8) & (np.abs(p @ up - c @ up) < 0.6)
ground = float(np.median((p @ up)[near]))
# A level frame: e_x across (the camera's right, made level), up, e_z forward (level).
ex = np.array([1, 0, 0], np.float32) - up * up[0]; ex /= np.linalg.norm(ex); ez = np.cross(ex, up); ez *= np.sign(ez[2])
q = np.stack([p @ ex, p @ up - ground, p @ ez], 1); m = np.stack([n @ ex, n @ up, n @ ez], 1)   # level coordinates: x across, y above ground, z forward

# ---- walls: vertical surfaces, as peaks in (direction, distance)
vert = (np.abs(m[:, 1]) < 0.3) & (q[:, 1] > 0.4)
th = np.arctan2(m[vert, 2], m[vert, 0]); qa = q[vert]; TB, RB = np.radians(3), 0.25
walls, left = [], np.ones(len(qa), bool)
for _ in range(40):
    if left.sum() < 1500: break
    tl, ql = th[left], qa[left]; best = (0, None)
    for t0 in np.arange(-np.pi, np.pi, TB):
        sel = np.abs(np.angle(np.exp(1j * (tl - t0)))) < TB * 1.5
        if sel.sum() < 800: continue
        rho = ql[sel, 0] * np.cos(t0) + ql[sel, 2] * np.sin(t0); hist, edges = np.histogram(rho, bins=np.arange(rho.min() - RB, rho.max() + RB, RB))
        hist = np.convolve(hist, [1, 1, 1], "same"); k = hist.argmax()
        if hist[k] > best[0]: best = (hist[k], (t0, edges[k] + RB / 2))
    if best[1] is None or best[0] < 800: break
    t0, r0 = best[1]
    for _ in range(3):                                                               # refine on the points near the plane that face its way
        nrm = np.array([np.cos(t0), np.sin(t0)]); dist = qa[:, 0] * nrm[0] + qa[:, 2] * nrm[1] - r0
        inl = left & (np.abs(dist) < 0.3) & (np.abs(np.angle(np.exp(1j * (th - t0)))) < np.radians(20))
        if inl.sum() < 500: break
        xy = qa[inl][:, [0, 2]]; cc = xy.mean(0); _, _, vt = np.linalg.svd(xy[::10] - cc, full_matrices=False); nn = vt[1] * np.sign(vt[1] @ nrm); t0 = float(np.arctan2(nn[1], nn[0])); r0 = float(cc @ nn)
    if inl.sum() < 500: left &= ~(np.abs(np.angle(np.exp(1j * (th - best[1][0])))) < TB * 1.5) | (np.abs(qa[:, 0] * np.cos(best[1][0]) + qa[:, 2] * np.sin(best[1][0]) - best[1][1]) > RB); continue
    nrm = np.array([np.cos(t0), np.sin(t0)]); along = np.array([-nrm[1], nrm[0]]); s = qa[inl][:, [0, 2]] @ along; hh = qa[inl][:, 1]
    # Stretches where the wall is seen: gaps of more than 1 m split it.
    order = np.argsort(s); ss, hs = s[order], hh[order]; cuts = np.nonzero(np.diff(ss) > 1.0)[0]; a = 0
    for b in list(cuts) + [len(ss) - 1]:
        seg_s, seg_h = ss[a:b + 1], hs[a:b + 1]; a = b + 1
        if len(seg_s) < 400 or seg_s[-1] - seg_s[0] < 0.8: continue
        walls.append({"normal": [float(nrm[0]), float(nrm[1])], "rho": r0, "s": [float(seg_s[0]), float(seg_s[-1])], "top": float(np.percentile(seg_h, 99)), "points": int(len(seg_s))})
    left &= ~inl

# ---- solids: wall slabs on a grid, then carved by what the camera sees through
h = 0.25; gx0, gz0 = -26.0, -8.0; GX, GY, GZ = 208, 56, 288                           # 52 m across, 14 m up, from 8 m behind the lens to 64 m out
solid = np.zeros((GX, GY, GZ), bool); cx = gx0 + (np.arange(GX) + 0.5) * h; cz = gz0 + (np.arange(GZ) + 0.5) * h; cy = (np.arange(GY) + 0.5) * h
XX, ZZ = np.meshgrid(cx, cz, indexing="ij")
for w in walls:
    nrm = np.array(w["normal"]); along = np.array([-nrm[1], nrm[0]]); d = XX * nrm[0] + ZZ * nrm[1] - w["rho"]; s = XX * along[0] + ZZ * along[1]
    foot = (d <= 0) & (d > -DEEP) & (s >= w["s"][0]) & (s <= w["s"][1])
    solid[:, :int(np.ceil(w["top"] / h)), :] |= foot[:, None, :]
# Carve: a cell the camera sees through (it lies in front of a seen surface along its ray) is air. Skies count as seen through.
CC = np.stack(np.meshgrid(cx, cy, cz, indexing="ij"), -1)                              # level coordinates of every cell
cam = CC[..., 0:1] * ex + (CC[..., 1:2] + ground) * up + CC[..., 2:3] * ez             # back to camera space
u = K[0, 0] * cam[..., 0] / np.maximum(cam[..., 2], 1e-3) + K[0, 2]; v = -K[1, 1] * cam[..., 1] / np.maximum(cam[..., 2], 1e-3) + K[1, 2]
inview = (cam[..., 2] > 0.3) & (u > 0) & (u < 1) & (v > 0) & (v < 1); iu = np.clip((u * W).astype(int), 0, W - 1); iv = np.clip((v * H).astype(int), 0, H - 1)
dread = np.where(z["mask"].astype(bool), z["depth"].astype(np.float32), 1e6)[iv, iu]
seen_through = inview & (cam[..., 2] < dread - 0.6)
carved = int((solid & seen_through).sum()); solid &= ~seen_through
# What the light render needs on top of the depth read's own surface: only the parts the camera cannot see (the body of
# each house behind its seen walls, and whatever is outside the frame), kept 0.3 m behind any seen surface.
hidden = solid & ~(inview & (cam[..., 2] < dread + 0.3))
solid[:, 0, :] = True                                                                  # the ground

# ---- check: the model's depth against the depth read, over the whole frame
us, vs = np.meshgrid((np.arange(0, W, 8) + 0.5) / W, (np.arange(0, H, 8) + 0.5) / H); ray = np.stack([(us - K[0, 2]) / K[0, 0], -(vs - K[1, 2]) / K[1, 1], np.ones_like(us)], -1)
rl = np.stack([ray @ ex, ray @ up, ray @ ez], -1); o = np.array([0, -ground, 0], np.float32) * 0 + np.array([0 * 1.0, (-ground), 0.0])   # the lens, in level coordinates: at height -ground above the ground
o = np.array([0.0, -ground, 0.0]); md = np.full(us.shape, np.inf, np.float32)
for t in np.arange(0.5, 64, 0.125):
    pt = o + rl * t; i = ((pt[..., 0] - gx0) / h).astype(int); j = (pt[..., 1] / h).astype(int); k = ((pt[..., 2] - gz0) / h).astype(int)
    inb = (i >= 0) & (i < GX) & (j >= 0) & (j < GY) & (k >= 0) & (k < GZ); hit = np.zeros(us.shape, bool); hit[inb] = solid[i[inb], j[inb], k[inb]]
    md = np.where(hit & ~np.isfinite(md), t * ray[..., 2], md)
dr = np.where(z["mask"].astype(bool), z["depth"].astype(np.float32), np.inf)[4::8, 4::8][:us.shape[0], :us.shape[1]]
both = np.isfinite(md) & np.isfinite(dr); rel = np.abs(md - dr)[both] / dr[both]
stats = {"walls": len(walls), "up": [round(float(x), 4) for x in up], "ground_m": round(ground, 3), "carved_cells": carved, "solid_share": round(float(solid.mean()), 3),
         "depth_rel_err_median": round(float(np.median(rel)), 3), "depth_within_10pct": round(float((rel < 0.1).mean()), 3),
         "read_surface_missing_in_model": round(float((np.isfinite(dr) & ~np.isfinite(md)).mean()), 3), "model_surface_where_read_has_sky": round(float((~np.isfinite(dr) & np.isfinite(md)).mean()), 3)}
# Pictures: plan at 2 m above ground with the wall stretches; model depth and read depth side by side.
plan = np.zeros((GZ, GX, 3), np.uint8); plan[solid[:, 8, :].T] = (90, 70, 50)
top = np.zeros((GZ, GX), np.float32); np.add.at(top, (np.clip(((q[:, 2] - gz0) / h).astype(int), 0, GZ - 1), np.clip(((q[:, 0] - gx0) / h).astype(int), 0, GX - 1)), (q[:, 1] > 0.4) * 1.0)
plan[..., 1] = np.maximum(plan[..., 1], np.clip(top * 12, 0, 255).astype(np.uint8)); plan = cv2.resize(plan[::-1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
for w in walls:
    nrm = np.array(w["normal"]); along = np.array([-nrm[1], nrm[0]]); a, b = (nrm * w["rho"] + along * w["s"][0]), (nrm * w["rho"] + along * w["s"][1])
    pa = (int((a[0] - gx0) / h * 4), int((GZ - (a[1] - gz0) / h) * 4)); pb = (int((b[0] - gx0) / h * 4), int((GZ - (b[1] - gz0) / h) * 4)); cv2.line(plan, pa, pb, (0, 255, 255), 2)
cv2.circle(plan, (int((0 - gx0) / h * 4), int((GZ - (0 - gz0) / h) * 4)), 6, (255, 255, 255), -1)
dv = lambda d: cv2.applyColorMap((np.clip(7.0 / np.where(np.isfinite(d), d, 1e6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
side = np.hstack([dv(dr), dv(md)]); side = cv2.resize(side, (plan.shape[1], int(side.shape[0] * plan.shape[1] / side.shape[1])))
cv2.imwrite(str(out / "check.jpg"), np.vstack([side, plan]), [cv2.IMWRITE_JPEG_QUALITY, 88])
np.savez_compressed(out / "solid.npz", hidden=hidden, solid=solid, h=h, origin=np.array([gx0, 0.0, gz0], np.float32), up=up, ex=ex, ez=ez, ground=ground)
(out / "model.json").write_text(json.dumps({"frame": {"up": up.tolist(), "ex": ex.tolist(), "ez": ez.tolist(), "ground_m": ground}, "deep_m": DEEP, "walls": walls, "stats": stats}, indent=1))
print("RESULT", json.dumps(stats)); print(json.dumps([{k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v] if isinstance(v, list) else v) for k, v in w.items()} for w in walls]))
