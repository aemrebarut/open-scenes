"""Give each lamp the reach it really has.

split_lights measures a lamp's light from a picture with that lamp off, and that picture only removed the light near
the lamp: the layer stops a few metres out. But the lamp also lights the houses opposite and the ground toward the
camera at a few percent of the sky's light. judges/reach.py shows it in the plate itself: on white snow outside the
measured layer, "no lamp" gets steadily redder where the light render says the lamp reaches. Left in the base, that
light does not dim when the lamp flickers or goes out.

Here the render (proxy/<tag>, grey surfaces, one pass per lamp and one for the sky) supplies the tail:
    share = pass_lamp / pass_sky * k        (k per colour: fitted where the lamp IS measured, as judges/relight does)
is the part of the base that is lamp light. Outside the measured layer that part moves from the base to the lamp's
layer: lamp += base * share, base *= 1 - share. Their sum, the plate, does not change. Share is smooth and low
resolution; the detail stays the plate's own, because it multiplies.

usage: extend_lights.py <scene_dir> <proxy_tag>     (after split_lights; then cables build, event_layers, air)
  rewrites the lamp-free picture and the two lamp layers (the copies cables keeps, if it has run), keeps the
  originals in bundle/before_reach/, writes bundle.json["reach"]
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, cv2

sd = Path(sys.argv[1]); P = sd / "proxy" / sys.argv[2]; B = json.loads((sd / "bundle/bundle.json").read_text()); g = B.get("light_gamma", 2.0)
src = sd / "bundle/with_cables" if (sd / "bundle/with_cables/base.jpg").exists() else sd / "bundle"; keep = sd / "bundle/before_reach"; keep.mkdir(exist_ok=True)
for n in ("base", "light_wall", "light_far"):
    if not (keep / f"{n}.jpg").exists(): shutil.copy(src / f"{n}.jpg", keep / f"{n}.jpg")
rd = lambda n: cv2.imread(str(keep / f"{n}.jpg")).astype(np.float32)[..., ::-1] / 255
to_lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4); to_srgb = lambda v: np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055)
base = to_lin(rd("base")); lights = {"wall": rd("light_wall") ** g, "far": rd("light_far") ** g}; H, W = base.shape[:2]
sky = np.load(P / "pass_sky.npy"); h, w = sky.shape[:2]; small = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA); blur = lambda x, s=3: cv2.GaussianBlur(x, (0, 0), s)
base_s = small(base); depth = small(cv2.imread(str(sd / "bundle/depth.png"), 0).astype(np.float32) / 255); surface = depth > 0.02
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
surf_w = blur(surface.astype(np.float32), 4) ** 2
moge_path = sd / "read/moge_raw.npz"
P3, N3 = None, None
if moge_path.exists():
    _z = np.load(moge_path)
    P3 = cv2.resize(_z["points"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    N3 = cv2.resize(_z["normal"].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    N3 = N3 / np.maximum(np.linalg.norm(N3, axis=-1, keepdims=True), 1e-4)
shares, report = {}, {}
for name in ("wall", "far"):
    meas = small(lights[name]); ratio = blur(np.load(P / f"pass_{name}.npy"), 2) / np.maximum(blur(sky, 2), 1e-4); pred = base_s * ratio
    m, p = blur(meas), blur(pred); sel = surface & (m.max(-1) > 0.004)
    k = np.array([float((m[..., c][sel] * p[..., c][sel]).sum() / max((p[..., c][sel] ** 2).sum(), 1e-9)) for c in range(3)])
    # Exact physical share of the total lit plate: r / (1 + r) where r = k_eff * (pass_lamp / pass_sky).
    # Unnormalized r = k * ratio exceeds 1.0 near the lamp and over-subtracts distant surfaces (and on the lamp's
    # own host building, the coarse isotropic point light ignores the lantern hood and building-corner shadow,
    # whereas split_lights already measured the exact shadowed falloff from wall_off.jpg across that entire facade).
    k_eff = k * (1.15 if name == "wall" else 1.0)
    r_p = np.clip(ratio * k_eff, 0, None)
    sh_p = r_p / (1.0 + r_p)
    host_excl = np.zeros((h, w), np.float32)
    is_ground = np.zeros((h, w), np.float32)
    if P3 is not None and surface.any():
        ml = lum(meas)
        bright = surface & (ml > max(float(np.percentile(ml[surface], 98.5)), 0.02))
        is_ground = ss(0.55, 0.80, np.abs(N3[..., 1]))
        if bright.any():
            host_z = float(np.median(P3[..., 2][bright]))
            host_y = float(np.median(P3[..., 1][bright]))
            # Host building walls (front facade and receding side wall) are already measured by wall_off.jpg;
            # keep full tail on ground snow and across-the-street opposite facades (in front of host_z).
            on_host_z = (1.0 - ss(4.0, 6.5, host_z - P3[..., 2])) * (1.0 - ss(10.0, 15.0, P3[..., 2] - host_z))
            above_hood = (1.0 - ss(host_y - 1.4, host_y - 0.3, P3[..., 1])) * (1.0 - ss(5.0, 8.0, np.abs(P3[..., 2] - host_z)))
            host_excl = blur(np.maximum(on_host_z * (1.0 - is_ground), above_hood), 3)
    L_p = (base_s + meas) * sh_p * ((1.0 - host_excl) * surf_w)[..., None]
    # Vertical surfaces: positive excess beyond already-measured meas.
    excess_v = np.maximum(L_p - meas, 0.0)
    sh_v = np.clip(blur(excess_v, 4) / np.maximum(blur(base_s, 4), 1e-4), 0.0, 0.55) * surf_w[..., None]
    if name == "wall" and P3 is not None:
        # On the snow road (is_ground), wall_off.jpg removes ~60% of the near-lamp warmth and leaves ~40% residual,
        # so subtracting 1.0 * meas leaves a warm horizontal stripe across the mid-road. Use one scalar unmeasured
        # fraction per pixel (preventing per-channel colour-crossover rings) blended cleanly across ground snow.
        part_g = np.clip(1.0 - 0.22 * lum(blur(meas, 6)) / np.maximum(lum(blur(L_p, 6)), 1e-5), 0.0, 1.0)
        sh_g = np.clip(sh_p * blur(part_g, 8)[..., None], 0.0, 0.55) * surf_w[..., None]
        gm = blur(is_ground, 4)[..., None]
        sh0 = gm * sh_g + (1.0 - gm) * sh_v
    else:
        sh0 = sh_v
    shares[name] = sh0; report[name] = {"k": [round(float(v), 4) for v in k]}
tot = shares["wall"] + shares["far"]; scale = np.minimum(1, 0.7 / np.maximum(tot, 1e-6)); q = [cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
up = lambda x: cv2.resize(x.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC); left = np.ones_like(base)
for name in ("wall", "far"):
    sh = np.clip(up(shares[name] * scale), 0, 0.7); add = base * sh; left -= sh
    report[name].update({"light_added_share_of_layer": round(float(add.sum() / max(lights[name].sum(), 1e-9)), 3), "base_given_up_median_where_added": round(float(np.median(sh[sh.max(-1) > 0.01])), 3), "area": round(float((sh.max(-1) > 0.01).mean()), 3)})
    cv2.imwrite(str(src / f"light_{name}.jpg"), (np.clip(lights[name] + add, 0, 1) ** (1 / g) * 255 + 0.5).astype(np.uint8)[..., ::-1], q)
cv2.imwrite(str(src / "base.jpg"), (np.clip(to_srgb(base * np.clip(left, 0.3, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1], q)
B["reach"] = {"proxy": sys.argv[2], **report}; (sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1)); print("RESULT", json.dumps(B["reach"]))
