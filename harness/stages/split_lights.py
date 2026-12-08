"""Split a plate into an ambient base and one layer per light, from "that light switched off" helper images.

    plate = base + sum(light_i)          (in linear light, exactly, by construction)

so the browser can scale each light on its own (flicker, a power cut) and still show the plate untouched when every
light is at 1. Helpers come from an image model, so each is first colour-matched to the plate over a region the
lights do not reach, and each light layer is cleaned of the small differences that are not light.

usage: split_lights.py <scene_dir>   (uses read/moge_raw.npz for the fog depth when it is there)
  reads   <scene_dir>/plate/plate.jpg, plate/helpers/wall_off.jpg, plate/helpers/all_off.jpg
  writes  <scene_dir>/bundle/{base.jpg, light_wall.jpg, light_far.jpg, off_fix.jpg, depth.png, plate.jpg, bundle.json} and plate/split_sheet.jpg
"""
import json, sys
from pathlib import Path
import numpy as np, cv2

scene = Path(sys.argv[1]); out = scene / "bundle"; out.mkdir(exist_ok=True)
LIGHT_GAMMA = 2.0  # light layers are stored as value ** (1 / LIGHT_GAMMA) so dim light keeps its precision in 8 bits


def lin(p):
    s = cv2.imread(str(p)).astype(np.float32)[..., ::-1] / 255
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def save(name, img, q=93):
    cv2.imwrite(str(out / name), (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])   # full colour resolution: halved colour shows as blocks where a lamp layer is taken away


def shift(a, b):
    """Sub-pixel translation of b against a, to confirm the helper kept the frame."""
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(srgb(x).astype(np.float32), cv2.COLOR_RGB2GRAY), (0, 0), 2)
    (dx, dy), resp = cv2.phaseCorrelate(cv2.Laplacian(g(a), cv2.CV_32F), cv2.Laplacian(g(b), cv2.CV_32F))
    return round(dx, 2), round(dy, 2), round(resp, 3)


def align_shift(src, dst):
    """Sub-pixel translation alignment of src onto dst using Laplacian phase correlation."""
    dx, dy, resp = shift(dst, src)
    if resp > 0.15 and abs(dx) < 8.0 and abs(dy) < 8.0:
        H_, W_ = src.shape[:2]
        M = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], np.float32)
        src = cv2.warpAffine(src, M, (W_, H_), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return src, (dx, dy, resp)


def apply_exclude_boxes(mask, boxes, feather_px=22):
    if not boxes:
        return mask
    H_, W_ = mask.shape[:2]
    excl = np.zeros((H_, W_), np.float32)
    for x0, y0, x1, y1 in boxes:
        excl[int(y0 * H_):int(y1 * H_), int(x0 * W_):int(x1 * W_)] = 1.0
    if feather_px > 0:
        excl = cv2.GaussianBlur(excl, (0, 0), feather_px)
    return mask * (1.0 - np.clip(excl, 0.0, 1.0))


def apply_exclude_polys(mask, polys, feather_px=4):
    if not polys:
        return mask
    H_, W_ = mask.shape[:2]
    excl = np.zeros((H_, W_), np.float32)
    for poly in polys:
        pts = np.array([[int(round(u * W_)), int(round(v * H_))] for u, v in poly], dtype=np.int32)
        cv2.fillPoly(excl, [pts], 1.0)
    if feather_px > 0:
        excl = cv2.GaussianBlur(excl, (0, 0), feather_px)
    return mask * (1.0 - np.clip(excl, 0.0, 1.0))


scfg = json.loads((scene / "scene.json").read_text()).get("split_lights", {}) if (scene / "scene.json").exists() else {}
hi_path = scene / "plate/plate_hi.jpg"
wall_hi_p = scene / "plate/helpers/wall_off_hi.jpg"
sign_hi_p = scene / "plate/helpers/sign_off_hi.jpg"
all_hi_p = scene / "plate/helpers/all_off_hi.jpg"
direct_hi = bool(scfg.get("direct_hi", False) and hi_path.exists() and wall_hi_p.exists() and all_hi_p.exists())
L_alley_out = None

if direct_hi:
    # Full 4K direct-helper separation: uses Topaz-cleaned 4K plate_hi, wall_off_hi, [sign_off_hi], all_off_hi directly so
    # dark off-states never multiply noisy 2K remainders by lit-plate stucco micro-ratios (zero wall speckle / chroma ghost).
    plate = lin(hi_path)
    do_align = scfg.get("align_helpers", True)
    _load_h = (lambda p: align_shift(lin(p), plate)) if do_align else (lambda p: (lin(p), (0.0, 0.0, 1.0)))
    wall_off, s_w = _load_h(wall_hi_p)
    all_off, s_a = _load_h(all_hi_p)
    has_sign_step = sign_hi_p.exists()
    sign_off, s_s = _load_h(sign_hi_p) if has_sign_step else (None, None)
    H, W = plate.shape[:2]
    scale_sig = W / 2752.0
    report = {"size": [W, H], "direct_hi": True, "shift_wall_off": list(s_w), "shift_all_off": list(s_a), "gain_wall_off": [1.0, 1.0, 1.0], "gain_all_off": [1.0, 1.0, 1.0]}
    if has_sign_step:
        report["shift_sign_off"] = list(s_s)

    def light_hi(on, off, floor, reach_sigma, reach_thresh, red_weight=0.0, warm_only=True, excl_boxes=None, excl_polys=None, excl_poly_feather=4.0):
        d = np.clip(on - off, 0, None)
        hs, ws = H // 2, W // 2
        ds_small = cv2.resize(d, (ws, hs), interpolation=cv2.INTER_AREA)
        lum_s = ds_small @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        sig_s = np.maximum(lum_s, red_weight * ds_small[..., 0]) if red_weight > 0 else lum_s
        rs = reach_sigma * (scale_sig * 0.5)
        reach = cv2.GaussianBlur(sig_s, (0, 0), rs)
        keep = np.clip((reach - reach_thresh) / (reach_thresh * 2), 0, 1)
        keep = cv2.GaussianBlur(keep, (0, 0), rs)
        if warm_only:
            ds_w = cv2.GaussianBlur(ds_small, (0, 0), 28 * scale_sig * 0.5)
            warm = np.clip((ds_w[..., 0] - ds_w[..., 2]) / (ds_w[..., 0] + ds_w[..., 2] + 1e-5) * 4, 0, 1)
            keep = keep * np.maximum(cv2.GaussianBlur(warm, (0, 0), 10 * scale_sig * 0.5), np.clip((cv2.GaussianBlur(lum_s, (0, 0), 3) - 0.08) / 0.1, 0, 1))
        if excl_boxes:
            keep = apply_exclude_boxes(keep, excl_boxes, feather_px=max(8, int(round(18 * scale_sig * 0.5))))
        if excl_polys:
            keep = apply_exclude_polys(keep, excl_polys, feather_px=max(2, int(round(excl_poly_feather * scale_sig * 0.5))))
        keep_full = cv2.resize(keep, (W, H), interpolation=cv2.INTER_LINEAR)
        eff_floor = floor * (1.0 - keep_full[..., None])
        d = np.clip(d - eff_floor, 0, None) * keep_full[..., None]
        return np.minimum(d, on)

    L_wall = light_hi(
        plate, wall_off,
        scfg.get("wall_floor", 0.0008),
        scfg.get("wall_reach_sigma", 16),
        scfg.get("wall_reach_thresh", 0.0020),
        red_weight=scfg.get("wall_red_weight", 0.65),
        warm_only=scfg.get("wall_warm_only", True),
        excl_boxes=scfg.get("wall_exclude_boxes"),
        excl_polys=scfg.get("wall_exclude_polys"),
        excl_poly_feather=scfg.get("wall_exclude_poly_feather", 4.0),
    )
    if has_sign_step:
        # 3-channel split: wall (interior) -> far (sign + OPEN) -> alley (side-wall gooseneck floodlight + pole/meter shadows)
        L_far = light_hi(
            plate - L_wall, sign_off,
            scfg.get("far_floor", 0.0005),
            scfg.get("far_reach_sigma", 14),
            scfg.get("far_reach_thresh", 0.0009),
            red_weight=scfg.get("far_red_weight", 0.0),
            warm_only=scfg.get("far_warm_only", False),
            excl_boxes=scfg.get("far_exclude_boxes"),
        )
        L_alley = light_hi(
            plate - L_wall - L_far, all_off,
            scfg.get("alley_floor", 0.0005),
            scfg.get("alley_reach_sigma", 14),
            scfg.get("alley_reach_thresh", 0.0009),
            red_weight=scfg.get("alley_red_weight", 0.0),
            warm_only=scfg.get("alley_warm_only", False),
            excl_boxes=scfg.get("alley_exclude_boxes"),
        )
        base = np.clip(plate - L_wall - L_far - L_alley, 0, None)
        L_alley_out = L_alley
    else:
        L_far = light_hi(
            plate - L_wall, all_off,
            scfg.get("far_floor", 0.0006),
            scfg.get("far_reach_sigma", 14),
            scfg.get("far_reach_thresh", 0.0010),
            red_weight=scfg.get("far_red_weight", 0.0),
            warm_only=scfg.get("far_warm_only", False),
            excl_boxes=scfg.get("far_exclude_boxes"),
        )
        base = np.clip(plate - L_wall - L_far, 0, None)
    if scfg.get("off_fix", True):
        _w_sig = np.maximum(L_wall @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0.65 * L_wall[..., 0])
        _reach = np.clip(cv2.GaussianBlur(cv2.resize(_w_sig, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (0, 0), 4) / 0.006, 0, 1)
        _reach = cv2.resize(_reach, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        _off_ref = wall_off - L_far - (L_alley_out if L_alley_out is not None else 0)
        _off_diff = cv2.resize(np.clip(_off_ref - base, 0, None) * _reach, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        off_fix = cv2.GaussianBlur(_off_diff, (0, 0), 2.5)
    else:
        off_fix = np.zeros((H // 4, W // 4, 3), np.float32)
    plate_out, L_wall_out, L_far_out = plate, L_wall, L_far
    report["plate_hi"] = [W, H]; report["lights_size"] = [W, H]
else:
    plate, wall_off, all_off = lin(scene / "plate/plate.jpg"), lin(scene / "plate/helpers/wall_off.jpg"), lin(scene / "plate/helpers/all_off.jpg")
    H, W = plate.shape[:2]
    report = {"size": [W, H], "shift_wall_off": shift(plate, wall_off), "shift_all_off": shift(plate, all_off)}

    # Colour match over a neutral region the lights do not reach (configurable via scene.json["split_lights"]["ref_box"]).
    ref = np.zeros((H, W), bool)
    if scfg.get("ref_box"):
        rx0, ry0, rx1, ry1 = scfg["ref_box"]
        ref[int(ry0 * H):int(ry1 * H), int(rx0 * W):int(rx1 * W)] = True
    else:
        ref[:, : W // 5] = True; ref[: H // 8, : W // 2] = True


    def match(src, dst):
        if scfg.get("match_color", True) is False:
            return src, [1.0, 1.0, 1.0]
        gains = []
        for c in range(3):
            ms, md = float(np.median(src[..., c][ref])), float(np.median(dst[..., c][ref]))
            gains.append(1.0 if ms < 1e-4 or md < 1e-4 else float(np.clip(md / ms, 0.7, 1.4)))
        gain = np.array(gains, np.float32)
        return src * gain, [round(float(g), 3) for g in gain]


    wall_off, report["gain_wall_off"] = match(wall_off, plate)
    all_off, report["gain_all_off"] = match(all_off, wall_off)


    def light(on, off, floor, reach_sigma, reach_thresh, red_weight=0.0, warm_only=True):
        """What a light adds: on - off, kept only where a smoothed version says light really lands.
        Drops the noise floor to zero inside the active reach so no residual glare halo is left in the base."""
        d = np.clip(on - off, 0, None)
        lum = d @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        sig = np.maximum(lum, red_weight * d[..., 0]) if red_weight > 0 else lum
        reach = cv2.GaussianBlur(sig, (0, 0), reach_sigma)
        keep = np.clip((reach - reach_thresh) / (reach_thresh * 2), 0, 1)
        keep = cv2.GaussianBlur(keep, (0, 0), reach_sigma)
        if warm_only:
            # Warm lamps: what they add has more red than blue. A helper's colour drift in sky and snow is blue
            # or neutral, so it fails this test and stays in the base.
            # Judged over a wide area, so the glow in the fog passes with the wall it belongs to; and anything bright
            # passes regardless, because the lamp's own glass clips to white.
            ds = cv2.GaussianBlur(d, (0, 0), 28); warm = np.clip((ds[..., 0] - ds[..., 2]) / (ds[..., 0] + ds[..., 2] + 1e-5) * 4, 0, 1)
            keep = keep * np.maximum(cv2.GaussianBlur(warm, (0, 0), 10), np.clip((cv2.GaussianBlur(lum, (0, 0), 3) - 0.08) / 0.1, 0, 1))
        # Inside active reach (keep -> 1), remove 100% of on - off (no leftover floor glare in base).
        eff_floor = floor * (1.0 - keep[..., None])
        d = np.clip(d - eff_floor, 0, None) * keep[..., None]
        return np.minimum(d, on)  # a light never adds more than is in the frame it is taken from


    L_wall = light(
        plate, wall_off,
        scfg.get("wall_floor", 0.001),
        scfg.get("wall_reach_sigma", 14),
        scfg.get("wall_reach_thresh", 0.0012),
        red_weight=scfg.get("wall_red_weight", 0.65),
        warm_only=scfg.get("wall_warm_only", True),
    )
    L_far = light(
        plate - L_wall, all_off,
        scfg.get("far_floor", 0.0015),
        scfg.get("far_reach_sigma", 10),
        scfg.get("far_reach_thresh", 0.004),
        red_weight=scfg.get("far_red_weight", 0.0),
        warm_only=scfg.get("far_warm_only", True),
    )
    # Optional radial window around far lamp's brightest spot (default 0.07 for foggy distant lamps; set far_window_r=null for near broad signs).
    far_win_r = scfg.get("far_window_r", 0.07) if "far_window_r" in scfg else 0.07
    if far_win_r is not None:
        _l = cv2.GaussianBlur(L_far.sum(-1), (0, 0), 6); _y, _x = np.unravel_index(_l.argmax(), _l.shape)
        _yy, _xx = np.mgrid[:H, :W]; _r = np.hypot(_xx - _x, _yy - _y) / W
        L_far *= np.clip(1 - (_r - far_win_r) / 0.09, 0, 1)[..., None] ** 2
    base = np.clip(plate - L_wall - L_far, 0, None)
    _w_sig = np.maximum(L_wall @ np.array([0.2126, 0.7152, 0.0722], np.float32), 0.65 * L_wall[..., 0])
    _reach = np.clip(cv2.GaussianBlur(_w_sig, (0, 0), 4) / 0.006, 0, 1)[..., None]
    off_fix = cv2.GaussianBlur(np.clip(wall_off - L_far - base, 0, None) * _reach, (0, 0), 1.5)

    if hi_path.exists():
        hi = lin(hi_path); Hh, Wh = hi.shape[:2]; up = lambda x: cv2.resize(x, (Wh, Hh), interpolation=cv2.INTER_CUBIC)
        low = lambda x: cv2.GaussianBlur(x, (0, 0), Wh / 90)
        hi = hi * np.clip(low(up(plate)) / np.maximum(low(hi), 1e-4), 0.5, 2.0)
        lw = np.array([0.2126, 0.7152, 0.0722], np.float32); upl = up(plate)
        ratio = np.clip((hi @ lw + 2e-3) / (upl @ lw + 2e-3), 0.33, 3.0)[..., None]
        uw, uf = np.clip(up(L_wall), 0, None), np.clip(up(L_far), 0, None)
        share = np.clip(cv2.GaussianBlur(((uw + uf) @ lw) / np.maximum(upl @ lw, 1e-4), (0, 0), 3), 0, 1)
        k = np.clip((share - 0.03) / 0.22, 0, 1)[..., None]; k = k * k * (3 - 2 * k)
        base = np.clip(hi - (uw + uf) * ratio, 0, None) * (1 - k) + up(base) * ratio * k
        base = np.minimum(base, hi)
        rest = np.clip(hi - base, 0, None); tot = uw + uf + 1e-6
        L_wall_out, L_far_out = rest * uw / tot, rest * uf / tot
        if (scene / "plate/repair_mask.png").exists(): report["repaired_share_of_frame"] = round(float((cv2.imread(str(scene / "plate/repair_mask.png"), 0) > 127).mean()), 4)
        plate_out = hi; report["plate_hi"] = [Wh, Hh]; report["lights_size"] = [Wh, Hh]
    else: plate_out = plate; L_wall_out, L_far_out = L_wall, L_far
save("base.jpg", srgb(base), 93)
save("light_wall.jpg", L_wall_out ** (1 / LIGHT_GAMMA), 93)
save("light_far.jpg", L_far_out ** (1 / LIGHT_GAMMA), 93)
if L_alley_out is not None:
    save("light_alley.jpg", L_alley_out ** (1 / LIGHT_GAMMA), 93)
    report["has_alley"] = True
off_fix_out = off_fix if direct_hi else cv2.resize(off_fix, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
cv2.imwrite(str(out / "off_fix.jpg"), (np.clip(off_fix_out, 0, 1) ** (1 / LIGHT_GAMMA) * 255 + 0.5).astype(np.uint8)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
report["off_fix"] = {"file": "off_fix.jpg", "largest": [round(float(v), 4) for v in off_fix.reshape(-1, 3).max(0)]}
recon = base + L_wall_out + L_far_out + (L_alley_out if L_alley_out is not None else 0)
err = np.abs(srgb(recon) - srgb(plate_out))                  # base + lights must give the plate back, at whichever size was built
report["rebuild_error_srgb_max"] = round(float(err.max()), 4); report["rebuild_error_srgb_p999"] = round(float(np.percentile(err[::4, ::4], 99.9)), 4)
report["light_share_of_frame"] = {"wall": round(float((L_wall.max(-1) > 0.002).mean()), 3), "far": round(float((L_far.max(-1) > 0.002).mean()), 3)}
if L_alley_out is not None:
    report["light_share_of_frame"]["alley"] = round(float((L_alley_out.max(-1) > 0.002).mean()), 3)

# Depth for the fog: inverse depth, 8 bits, nearest = 255, sky = 0.
if (scene / "read/moge_raw.npz").exists():
    z = np.load(scene / "read/moge_raw.npz"); d = z["depth"].astype(np.float32); m = z["mask"].astype(bool) & np.isfinite(d)
    near = float(np.percentile(d[m], 0.5)); inv = np.where(m, near / np.maximum(d, near), 0).astype(np.float32)
    inv = cv2.resize(inv, (1376, 768) if direct_hi else (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out / "depth.png"), (inv * 255 + 0.5).astype(np.uint8))
    report["depth_near_m"] = round(near, 2); report["sky_fraction"] = round(float((~m).mean()), 3)

# Where each lamp sits (brightest spot of its layer), for the glow and the sound.
def peak(L):
    Ls = cv2.resize(L.sum(-1), (1376, 768), interpolation=cv2.INTER_AREA) if direct_hi else L.sum(-1)
    lum = cv2.GaussianBlur(Ls, (0, 0), 4); y, x = np.unravel_index(lum.argmax(), lum.shape)
    return [round(x / Ls.shape[1], 4), round(y / Ls.shape[0], 4)]

report["lamp_wall_uv"], report["lamp_far_uv"] = peak(L_wall), peak(L_far)
if L_alley_out is not None:
    report["lamp_alley_uv"] = peak(L_alley_out)
report["light_gamma"] = LIGHT_GAMMA
(out / "bundle.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

t = lambda x: cv2.resize((np.clip(x, 0, 1) * 255).astype(np.uint8)[..., ::-1], (1376, 768) if direct_hi else (W // 2, H // 2), interpolation=cv2.INTER_AREA)
sheet = np.vstack([np.hstack([t(srgb(plate)), t(srgb(base))]), np.hstack([t(srgb(L_wall * 3)), t(srgb(L_far * 3))])])
save("plate.jpg", srgb(plate_out), 93)
cv2.imwrite(str(scene / "plate/split_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
