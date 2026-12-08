"""What the browser needs to put particles (snow) in the street's real space: the camera, where the lamps are in
metres, how strongly each lamp lights a snowflake at a given distance, and how bright a flake is under the sky alone.

Lamp strength is measured, not chosen: a lamp's layer shows the light it puts on walls and ground whose distance to
the lamp is known from the depth read, so  radiance * distance^2 / cos  over those surfaces gives the lamp's
strength in the plate's own units. A flake is then scaled from a lit wall to a lit ice particle.

usage: air.py <scene_dir> [proxy_tag]     (after split_lights; reads read/moge_raw.npz and bundle/)
  writes bundle.json["air"]
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

sd = Path(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else None
B = json.loads((sd / "bundle/bundle.json").read_text()); z = np.load(sd / "read/moge_raw.npz")
P = z["points"].astype(np.float32) * np.array([1, -1, 1], np.float32)      # camera space: x right, y up, z forward, metres
N = z["normal"].astype(np.float32) * np.array([1, -1, 1], np.float32); ok = z["mask"].astype(bool) & np.isfinite(P).all(-1)
H, W = ok.shape; K = z["intrinsics"]
lin = lambda p: (lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4))(cv2.resize(cv2.imread(str(p)), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., ::-1] / 255)
layer = lambda p: (cv2.resize(cv2.imread(str(p)), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)[..., ::-1] / 255) ** B.get("light_gamma", 2.0)
base, Lw, Lf = lin(sd / "bundle/base.jpg"), layer(sd / "bundle/light_wall.jpg"), layer(sd / "bundle/light_far.jpg")


def lamp_at(uv):
    """The lamp's place: the surface seen at its pixel, a little toward the camera (the glass, not the wall behind)."""
    x, y = int(uv[0] * W), int(uv[1] * H); win = P[max(0, y - 6):y + 7, max(0, x - 6):x + 7][ok[max(0, y - 6):y + 7, max(0, x - 6):x + 7]]
    d = np.median(np.linalg.norm(win, axis=1)) if len(win) else 30.0; d -= 0.25
    ray = np.array([(uv[0] - K[0, 2]) / K[0, 0], -(uv[1] - K[1, 2]) / K[1, 1], 1.0]); return (ray / np.linalg.norm(ray) * d).astype(np.float32)


lamps = {"wall": lamp_at(B["lamp_wall_uv"]), "far": lamp_at(B["lamp_far_uv"])}
pj = sd / f"proxy/{tag}/proxy_v0.json" if tag else None
if pj and pj.exists():                                                     # the proxy stage measured them already: Blender camera space is x right, y up, -z forward
    q = json.loads(pj.read_text()); lamps = {"wall": np.array(q["wall_lamp_m"], np.float32) * [1, 1, -1], "far": np.array(q["far_lamp_m"], np.float32) * [1, 1, -1]}


def strength(L, lamp):
    d = lamp - P; r = np.linalg.norm(d, axis=-1); cos = np.abs((N * d).sum(-1)) / np.maximum(r, 1e-3)
    lum = L @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    m = ok & (r > 1.5) & (r < 9) & (cos > 0.35) & (lum > 0.004) & (L.max(-1) < 0.6)
    k = np.median((L[m] * (r[m] ** 2 / cos[m])[:, None]), axis=0) if m.sum() > 500 else None
    return k, int(m.sum())


acfg = json.loads((sd / "scene.json").read_text()).get("air", {}) if (sd / "scene.json").exists() else {}
out = {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "near_m": B["depth_near_m"], "fog_sigma": float(acfg.get("fog_sigma", 0.03))}
FLAKE = 1.25   # a lit flake against a lit plaster wall facing the lamp: brighter albedo, but a small rough ball rather than a facing surface
for name, L in (("wall", Lw), ("far", Lf)):
    k, n = strength(L, lamps[name])
    if k is None:                                                          # too little lit surface near it (a lamp deep in fog, or no second lamp in daylight): take its colour from its layer if any, else zero
        m_lit = L.max(-1) > 0.02
        if int(m_lit.sum()) > 0:
            c = L[m_lit].mean(0)
            ref_scale = (max(out["k_wall"]) / FLAKE) if ("k_wall" in out and max(out["k_wall"]) > 0) else float(c.max())
            k = c / max(float(c.max()), 1e-6) * ref_scale
        else:
            k = np.zeros(3, np.float32)
    out[f"lamp_{name}_m"] = [round(float(v), 2) for v in lamps[name]]; out[f"k_{name}"] = [round(float(v * FLAKE), 4) for v in k]; out[f"n_{name}"] = n
# Under the sky alone: snow lying on the ground and roofs, away from the lamps, shows what the sky gives a white surface.
# "Away from the lamps" is where the lamps give under a tenth of the light, not where their layers are empty: since
# extend_lights the layers reach across the whole street at a few percent, and an absolute cut-off left only the
# darkest corners (flakes came out a third as bright).
lumw = (Lw + Lf).sum(-1); up = ok & (np.abs(N[..., 1]) > 0.85) & (lumw < 0.1 * (base.sum(-1) + lumw))
if int(up.sum()) < 50:
    up = ok & (lumw < 0.1 * (base.sum(-1) + lumw))
snow = base[up]; bright = snow[snow.sum(-1) > np.percentile(snow.sum(-1), 60)]
out["ambient"] = [round(float(v) * 0.9, 4) for v in np.median(bright, axis=0)]   # a flake in the air is lit from all round: the sky above and the snow below; out["n_ambient"] = int(len(bright))

# How strongly the fog scatters a lamp's light toward the lens, fitted to the plate's own glow: along rays that pass the
# wall lamp against sky or far background, sum what the lamp would scatter in (strength / r^2, the forward peak of fog
# droplets, the fog's dimming on the way in and out) and compare with what the lamp's layer shows there.
uv = np.stack(np.meshgrid((np.arange(W) + 0.5) / W, (np.arange(H) + 0.5) / H), -1)[::8, ::8]
dn = np.dstack([(uv[..., 0] - K[0, 2]) / K[0, 0], -(uv[..., 1] - K[1, 2]) / K[1, 1], np.ones(uv.shape[:2])]); dn /= np.linalg.norm(dn, axis=-1, keepdims=True)
depth = np.where(ok, np.linalg.norm(P, axis=-1), 90.0)[::8, ::8]; L = lamps["wall"]; sig = out["fog_sigma"]
t = np.linspace(0.5, 90, 360)[None, None, :]; pts = dn[..., None, :] * t[..., None]; d = L - pts; r = np.linalg.norm(d, axis=-1)
cosang = (d * pts).sum(-1) / np.maximum(r * t, 1e-4); fwd = np.minimum((1 - 0.75 ** 2) / (1 + 0.75 ** 2 - 2 * 0.75 * cosang) ** 1.5, 9.0)
pred = (np.where(t < depth[..., None], fwd * np.exp(-sig * (r + t)) / (r * r + 0.04), 0).sum(-1) * (t[0, 0, 1] - t[0, 0, 0]))[..., None] * np.array(out["k_wall"])
meas = Lw[::8, ::8]; sel = (depth > np.linalg.norm(L) + 6) & (pred[..., 0] > np.percentile(pred[..., 0], 70)) & (meas.max(-1) < 0.5)
denom = float((pred[sel] ** 2).sum()) if sel.sum() > 50 else 0.0
out["fog_scatter"] = round(float((meas[sel] * pred[sel]).sum() / denom), 5) if denom > 1e-8 else 0.02; out["n_fog_scatter"] = int(sel.sum())
if acfg.get("fog_scatter_min") is not None:
    out["fog_scatter"] = max(out["fog_scatter"], float(acfg["fog_scatter_min"]))
if sel.sum() > 50 and denom > 1e-8 and np.std(meas[sel][:, 0]) > 1e-7 and np.std(pred[sel][:, 0]) > 1e-7:
    _corr = float(np.corrcoef(meas[sel][:, 0], pred[sel][:, 0])[0, 1])
    if np.isfinite(_corr): out["fog_scatter_corr"] = round(_corr, 3)
# A passing car's headlights on the flakes. The sweep's light on walls and ground is in the event atlas; the same way a
# lamp's strength is read from its layer (radiance * distance^2 / cos on surfaces the light plainly reaches), the
# headlights' strength is read from the atlas's middle key, where the car points straight down the street. The car's
# path is the one stages/event_headlights.py rendered (here in camera space: x right, y up, z forward).
ev = B.get("events", {}).get("headlights")
if ev:
    car_files = sorted((sd / "proxy").glob("*/headlights_car.json"), key=lambda p: p.stat().st_mtime)
    car = json.loads(car_files[-1].read_text()) if car_files else {"x": [-3.5, 1.5], "y": -0.85, "z_behind": 5.0, "z_swing": 1.5, "yaw_deg": [-42, 42], "dip_deg": 0, "edge_deg": 69, "core_deg": 60, "beam": "dipped"}
    def beam_shape(az, el):                                                # as in stages/event_headlights.py and the browser's beamShape
        below = np.clip((0.5 - (el + 0.6)) / 2.0, 0, 1); below = below * below * (3 - 2 * below)
        return 0.05 * np.exp(-(el / 25.0) ** 2 - (az / 45.0) ** 2) + below * (np.exp(-((el + 2.5) / 4.0) ** 2 - (az / 18.0) ** 2) + 0.22 * np.exp(-((el + 2.5) / 14.0) ** 2 - (az / 38.0) ** 2))
    atlas = (cv2.imread(str(sd / "bundle" / ev["file"])).astype(np.float32)[..., ::-1] / 255) ** 2; tw, th = atlas.shape[1] // ev["cols"], atlas.shape[0] // ev["rows"]
    # Pick the key whose yaw is closest to 0 deg (pointing straight down the street).
    y0, y1 = car["yaw_deg"]
    kmid = int(np.argmin([abs(y0 + (y1 - y0) * (k / max(1, ev["keys"] - 1))) for k in range(ev["keys"])]))
    Lh = cv2.resize(atlas[(kmid // ev["cols"]) * th:(kmid // ev["cols"] + 1) * th, (kmid % ev["cols"]) * tw:(kmid % ev["cols"] + 1) * tw], (W, H), interpolation=cv2.INTER_AREA)
    am = kmid / max(1, ev["keys"] - 1)
    yaw = np.radians(y0 + (y1 - y0) * am)
    dip = np.radians(car.get("dip_deg", 0.0))
    axis = np.array([np.sin(yaw) * np.cos(dip), -np.sin(dip), np.cos(yaw) * np.cos(dip)], np.float32)
    right = np.array([axis[2], 0.0, -axis[0]], np.float32)
    right /= max(float(np.linalg.norm(right)), 1e-6)
    up_b = np.cross(axis, right)
    if car.get("mode") == "arc":
        hp = np.array([car["xc"] - car["radius"] * np.cos(yaw), car["y"], -(car["zc"] - car["radius"] * np.sin(yaw))], np.float32)
    else:
        hp = np.array([car["x"][0] + (car["x"][1] - car["x"][0]) * am, car["y"], -(car["z_behind"] - car["z_swing"] * np.sin(np.pi * am))], np.float32)
    d = P - hp; r = np.maximum(np.linalg.norm(d, axis=-1), 1e-3); v = d / r[..., None]; fw = v @ axis; cos = np.abs((N * d).sum(-1)) / r
    shape = beam_shape(np.degrees(np.arctan2(v @ right, np.maximum(fw, 1e-3))), np.degrees(np.arctan2(v @ up_b, np.maximum(fw, 1e-3))))
    # Where the beam itself plainly lands (not its stray light, where what comes off the lit snow is as strong).
    m = ok & (fw > 0.05) & (shape > 0.25) & (cos > 0.08) & (Lh.max(-1) > 0.004) & (Lh.max(-1) < 0.9) & (r < 40)
    if m.sum() > 500:
        q = Lh[m] * (r[m] ** 2 / (cos[m] * shape[m]))[:, None]; kh = np.median(q, axis=0); ev["car"] = car; ev["k_flake"] = [round(float(x * FLAKE), 3) for x in kh]; ev["n_flake"] = int(m.sum())
        ev["k_spread"] = [round(float(x), 2) for x in np.percentile(q.mean(-1), [25, 75]) / max(float(kh.mean()), 1e-6)]
        ev["k_ratio"] = [round(float(x), 3) for x in np.median(Lh[m] / np.maximum(base[m], 2e-3) * (r[m] ** 2 / (cos[m] * shape[m]))[:, None], axis=0)]   # the same as a multiple of the lamp-free picture: for surfaces the browser lights itself (objects)
B["air"] = out; (sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1)); print("RESULT", json.dumps(out))
