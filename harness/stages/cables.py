"""Overhead cables as real objects: found in the plate, lifted into the street's space, taken out of the picture, and
handed to the browser as 3D curves it can swing in the wind and draw back in.

  find    (this machine; ANTHROPIC_API_KEY in .env) a vision model points at each cable hanging free in the air, roughly.
          writes plate/cables_found.json
              uv run --with anthropic --with opencv-python-headless --with numpy harness/stages/cables.py find <scene_dir>
  build   (the worker, after split_lights) each rough line is snapped to the dark ridge it points at and followed end
          to end; its ends get their distance from the depth read at what they are fixed to, and the sag is fitted in
          3D. Along the cable the picture is measured: how dark the core is in the lamp-free base and in each lamp's
          layer, and how wide the line is. Then the cable is painted out of base and lamp layers (not out of plate.jpg,
          which stays the untouched picture), because the browser now draws it.
          writes bundle.json["cables"], bundle/{base,light_wall,light_far}.jpg, proxy/cables_check.jpg
              cables.py build <scene_dir>

What the browser gets per cable: its rest shape as points in metres (camera space: x right, y up, z forward), the
colour of its core at each point in each layer, its width, its diameter and weight per metre, its sag and length, and
which ends are fixed in view (a cable that leaves the frame is assumed to run on to a support 0.6 of its seen length
further: a guess, flagged).
"""
import base64, json, os, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
N = 65                      # points per cable
FIND = """This is a photograph of a street. Find every overhead cable or wire that hangs free in the air between two \
supports (pole to house, house to house, pole to out of frame). Not cables clipped along a wall, not pipes, not gutters, \
not railings.

Several cables often run side by side from the same pole: list each one separately if you can tell them apart. For each \
cable give 5 to 9 points along it in order from one end to the other, as fractions of the picture (x from the left, y \
from the top, 0 to 1), following its curve; say what each end is fixed to, and whether each end is visible in the \
picture or the cable leaves the frame there."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["cables"], "properties": {"cables": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["points", "start", "end", "start_in_frame", "end_in_frame"], "properties": {
        "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        "start": {"type": "string"}, "end": {"type": "string"}, "start_in_frame": {"type": "boolean"}, "end_in_frame": {"type": "boolean"}}}}}}


def find(sd):
    import anthropic
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    p = sd / "plate/plate_hi.jpg"; p = p if p.exists() else sd / "plate/plate.jpg"; img = cv2.imread(str(p)); H, W = img.shape[:2]
    # Twice: the whole frame, and its upper two thirds enlarged, where the cables are; the second reading is the finer one.
    small = cv2.resize(img, (1568, round(1568 * H / W)), interpolation=cv2.INTER_AREA)
    pic = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()}}
    r = anthropic.Anthropic().beta.messages.create(
        model="claude-opus-5-5", max_tokens=16000, thinking={"type": "adaptive"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}}, messages=[{"role": "user", "content": [pic, {"type": "text", "text": FIND}]}])
    out = json.loads(next(b.text for b in r.content if b.type == "text"))
    (sd / "plate/cables_found.json").write_text(json.dumps(out, indent=1)); print("RESULT", json.dumps({"cables": len(out["cables"]), "ends": [[c["start"], c["end"]] for c in out["cables"]]}))


def ridge(lum):
    """How much each pixel looks like the middle of a thin dark line (largest curvature across it), over three widths."""
    best = np.zeros_like(lum)
    for s in (1.5, 2.5, 4.0):
        g = cv2.GaussianBlur(lum, (0, 0), s); xx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3); yy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3); xy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
        lam = (xx + yy) / 2 + np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)              # largest eigenvalue: positive across a dark line
        best = np.maximum(best, s * s * np.clip(lam, 0, None) / (g + 0.02))        # relative to how bright it is there
    return best


def trace(R, pts, reach=70, M=240):
    """Follow the ridge near a rough polyline: at M stations along it, the offset across it (within reach px) that
    keeps to the ridge and changes smoothly from station to station (dynamic programming)."""
    pts = np.array(pts, np.float32); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.linspace(0, cum[-1], M); P = np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], 1)
    T = np.gradient(P, axis=0); T = cv2.GaussianBlur(T, (1, 0), 6); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6; Nm = np.stack([-T[:, 1], T[:, 0]], 1)
    offs = np.arange(-reach, reach + 1, dtype=np.float32); X = P[:, None, 0] + Nm[:, None, 0] * offs; Y = P[:, None, 1] + Nm[:, None, 1] * offs
    val = cv2.remap(R, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    val = val / (np.percentile(val, 99.5) + 1e-6); K = len(offs); cost = np.zeros((M, K), np.float32); back = np.zeros((M, K), np.int32); cost[0] = -val[0]
    jump = 4                                                                        # px of sideways change allowed per station
    for i in range(1, M):
        prev = cost[i - 1]; best = np.full(K, 1e9, np.float32); arg = np.zeros(K, np.int32)
        for d in range(-jump, jump + 1):
            c = np.roll(prev, d) + 0.02 * d * d
            if d > 0: c[:d] = 1e9
            if d < 0: c[d:] = 1e9
            m = c < best; best[m] = c[m]; arg[m] = (np.arange(K) - d)[m]
        cost[i] = best - val[i]; back[i] = arg
    k = int(cost[-1].argmin()); path = np.zeros(M, np.int32)
    for i in range(M - 1, -1, -1): path[i] = k; k = back[i, k]
    return np.stack([X[np.arange(M), path], Y[np.arange(M), path]], 1), val[np.arange(M), path]


def build(sd):
    B = json.loads((sd / "bundle/bundle.json").read_text()); found = json.loads((sd / "plate/cables_found.json").read_text())["cables"]
    z = np.load(sd / "read/moge_raw.npz"); K = z["intrinsics"]; depth = z["depth"].astype(np.float32); ok = z["mask"].astype(bool) & np.isfinite(depth)
    g = B.get("light_gamma", 2.0); rd = lambda n: cv2.imread(str(sd / f"bundle/{n}.jpg")).astype(np.float32)[..., ::-1] / 255
    keep = sd / "bundle/with_cables"; keep.mkdir(exist_ok=True)                    # the layers as split_lights left them, so build can be run again
    fresh = B.get("cables") is None                                                 # split_lights rewrites bundle.json, so no "cables" key means fresh layers
    for n in ("base", "light_wall", "light_far"):
        if fresh: cv2.imwrite(str(keep / f"{n}.jpg"), cv2.imread(str(sd / f"bundle/{n}.jpg")), [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    rk = lambda n: cv2.imread(str(keep / f"{n}.jpg")).astype(np.float32)[..., ::-1] / 255
    lin = lambda s: np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)
    base8, wall8, far8 = rk("base"), rk("light_wall"), rk("light_far"); H, W = base8.shape[:2]
    if wall8.shape[:2] != (H, W): wall8 = cv2.resize(wall8, (W, H), interpolation=cv2.INTER_CUBIC); far8 = cv2.resize(far8, (W, H), interpolation=cv2.INTER_CUBIC)
    base, wall, far = lin(base8), wall8 ** g, far8 ** g; lw = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lum = (base + wall + far) @ lw; R = ridge(np.sqrt(lum).astype(np.float32))
    Hd, Wd = depth.shape; fxp, fyp = K[0, 0] * W, K[1, 1] * H                       # focal lengths in plate pixels

    def depth_at(px, py, r=0.012):
        """Distance of what a cable end is fixed to: the nearest surface in a small window around it (the cable itself is too thin for the depth read)."""
        x, y = int(px / W * Wd), int(py / H * Hd); k = int(r * Wd); win = depth[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1]; m = ok[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1]
        return float(np.percentile(win[m], 20)) if m.sum() > 8 else None

    spans, lines, stays = [], [], []; check = (np.clip(base + wall + far, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1].copy(); taken = np.zeros((H, W), np.uint8)
    for ci, c in enumerate(found):
        pts = [[p[0] * W, p[1] * H] for p in c["points"] if len(p) == 2]
        if len(pts) < 2: continue
        P, v = trace(R * (taken == 0), pts)
        # Keep the stretch where the ridge is really there (a cable ends at its fixing; a rough line may overshoot).
        on = cv2.GaussianBlur((v > 0.12).astype(np.float32)[None], (0, 0), 4)[0] > 0.5; idx = np.nonzero(on)[0]
        if len(idx) < 60: continue
        P = P[idx[0]:idx[-1] + 1]; v = v[idx[0]:idx[-1] + 1]
        if float((v > 0.12).mean()) < 0.6: continue                                 # mostly not on a line: the model pointed at nothing
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); t = np.linspace(0, s[-1], N)
        Q = np.stack([np.interp(t, s, cv2.GaussianBlur(P[:, :1], (1, 0), 2)[:, 0]), np.interp(t, s, cv2.GaussianBlur(P[:, 1:], (1, 0), 2)[:, 0])], 1)
        # The traced line wobbles by a pixel or so from station to station; a cable does not. A smooth curve through it.
        tq = np.linspace(-1, 1, N); Q = np.stack([np.polyval(np.polyfit(tq, Q[:, i], 7), tq) for i in (0, 1)], 1)
        ends = [Q[0].copy(), Q[-1].copy()]
        cv2.polylines(taken, [Q.astype(np.int32)], False, 255, 9)                    # two cables may not snap to the same ridge
        inside = [bool(c["start_in_frame"]) and 4 < Q[0, 0] < W - 5 and 4 < Q[0, 1] < H - 5, bool(c["end_in_frame"]) and 4 < Q[-1, 0] < W - 5 and 4 < Q[-1, 1] < H - 5]
        # What a cable is fixed with (insulators, clamps, a knot of slack) stays in the picture: the drawn cable starts a
        # little way out from each fixing, where it is a plain line, and joins the photographed stub there.
        cut = max(2, int(round(N * 0.05))); lo, hi_ = (cut if inside[0] else 0), (N - cut if inside[1] else N)
        s2 = np.linspace(lo, hi_ - 1, N); Q = np.stack([np.interp(s2, np.arange(N), Q[:, 0]), np.interp(s2, np.arange(N), Q[:, 1])], 1)
        za, zb = (depth_at(*ends[0]) if inside[0] else None), (depth_at(*ends[1]) if inside[1] else None)
        guessed = za is None or zb is None
        if za is None and zb is None: za = zb = 15.0
        za, zb = (za if za is not None else zb), (zb if zb is not None else za)
        ray = lambda q: np.array([(q[0] / W - K[0, 2]) / K[0, 0], -(q[1] / H - K[1, 2]) / K[1, 1], 1.0])
        A3, B3 = ray(Q[0]) * za, ray(Q[-1]) * zb
        # Sag: the vertical drop at mid-span that best reproduces the traced line.
        dense = np.linspace(0, 1, 400)
        def err(sag):
            C3 = A3[None] + (B3 - A3)[None] * dense[:, None]; C3[:, 1] -= sag * 4 * dense * (1 - dense)
            uvp = np.stack([(K[0, 0] * C3[:, 0] / C3[:, 2] + K[0, 2]) * W, (-K[1, 1] * C3[:, 1] / C3[:, 2] + K[1, 2]) * H], 1)
            dist = np.linalg.norm(Q[:, None] - uvp[None], axis=2); near = dist.argmin(1)       # each traced point against the nearest point of the curve
            return float(np.sqrt(np.mean(dist[np.arange(N), near] ** 2))), C3[near, 2]
        sags = np.linspace(0.0, 4.0, 201); e = [err(x)[0] for x in sags]; sag = float(sags[int(np.argmin(e))]); fit_px, zfit = err(sag)
        # Rest shape: each point on the ray through its traced pixel, at the fitted curve's distance there. So the cable
        # is drawn exactly where the photograph has it, and the fit only supplies depth.
        rest = np.stack([ray(q) * zfit[i] for i, q in enumerate(Q)]); Q0, z0 = Q.copy(), zfit.copy()
        # Only the stretch that hangs in free air is taken out and moved. Where something as near as the cable stands
        # right beside its line (the pole it passes, an insulator, the eave it is clipped to), what is "behind" it cannot
        # be told from its two sides, and it does not swing there anyway: that stretch stays in the picture.
        Tq = np.gradient(Q, axis=0); Tq /= np.linalg.norm(Tq, axis=1, keepdims=True) + 1e-6; Nq = np.stack([-Tq[:, 1], Tq[:, 0]], 1); beside = np.zeros(N, bool)
        for sgn in (-1, 1):
            for off in (10, 18, 28):
                xs = np.clip(((Q[:, 0] + Nq[:, 0] * sgn * off) / W * Wd).astype(int), 0, Wd - 1); ys = np.clip(((Q[:, 1] + Nq[:, 1] * sgn * off) / H * Hd).astype(int), 0, Hd - 1)
                beside |= ok[ys, xs] & (depth[ys, xs] < zfit + 1.0)
        runs, i = [], 0
        while i < N:
            if beside[i]: i += 1; continue
            j = i
            while j + 1 < N and not beside[j + 1]: j += 1
            runs.append((i, j)); i = j + 1
        if not runs: stays.append((Q0, z0)); continue
        i0, i1 = max(runs, key=lambda r: r[1] - r[0]); i0, i1 = (i0 + 2 if i0 > 0 else 0), (i1 - 2 if i1 < N - 1 else N - 1)
        if i1 - i0 < N * 0.3: stays.append((Q0, z0)); continue                                               # hardly any of it hangs free
        if i0 > 0: stays.append((Q0[:i0 + 2], z0[:i0 + 2]))
        if i1 < N - 1: stays.append((Q0[i1 - 1:], z0[i1 - 1:]))
        if (i0, i1) != (0, N - 1):
            s3 = np.linspace(i0, i1, N); Q = np.stack([np.interp(s3, np.arange(N), Q[:, 0]), np.interp(s3, np.arange(N), Q[:, 1])], 1); zfit = np.interp(s3, np.arange(N), zfit)
            rest = np.stack([ray(q) * zfit[i] for i, q in enumerate(Q)]); sag *= ((i1 - i0) / (N - 1)) ** 2; A3, B3 = rest[0], rest[-1]
            inside = [inside[0] or i0 > 0, inside[1] or i1 < N - 1]                   # an end cut at a support is a fixed end
        # Measure across the cable at each point: background (either side), core, width.
        T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6; Nm = np.stack([-T[:, 1], T[:, 0]], 1)
        d = np.arange(-14, 15, dtype=np.float32); X = (Q[:, None, 0] + Nm[:, None, 0] * d).astype(np.float32); Y = (Q[:, None, 1] + Nm[:, None, 1] * d).astype(np.float32)
        prof = lambda im: cv2.remap(im, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)   # (N, 29, 3)
        pb, pw, pf = prof(base.astype(np.float32)), prof(wall.astype(np.float32)), prof(far.astype(np.float32)); far_side = (np.abs(d) >= 8)
        bg = lambda p: np.median(p[:, far_side], axis=1); core = lambda p: p[:, 14]
        tot = (pb + pw + pf) @ lw; deficit = np.clip(np.median(tot[:, far_side], axis=1)[:, None] - tot, 0, None); peak = deficit[:, 12:17].max(1)
        sig = (deficit[:, 6:23].sum(1) / np.maximum(peak, 1e-5) / 2.5066)[peak > np.percentile(peak, 30)]; sigma = float(np.clip(np.median(sig), 0.8, 6.0))
        smooth = lambda a: cv2.GaussianBlur(a.astype(np.float32), (1, 0), 1.2).reshape(a.shape)
        cols = {n: smooth(core(p)) for n, p in (("base", pb), ("wall", pw), ("far", pf))}
        contrast = float(np.median(peak / np.maximum(np.median(tot[:, far_side], axis=1), 1e-4)))
        if contrast < 0.04: continue                                                 # no visible line here
        zmid = float(rest[N // 2, 2]); width_m = max(0.0, (2.355 * sigma) ** 2 - 2.0 ** 2) ** 0.5 / fxp * zmid   # less about 2 px of lens and resampling blur
        dia = float(np.clip(width_m, 0.006, 0.03)); length = float(np.linalg.norm(B3 - A3))
        fixed = [bool(inside[0]), bool(inside[1])]
        spans.append({"rest_m": np.round(rest, 4).tolist(), "base": np.round(cols["base"], 4).tolist(), "wall": np.round(cols["wall"], 4).tolist(), "far": np.round(cols["far"], 4).tolist(),
                      "sigma_plate_px": round(sigma, 2), "diameter_m": round(dia, 4), "kg_per_m": round(1500 * np.pi * dia * dia / 4, 4), "sag_m": round(max(sag, 0.05), 3), "length_m": round(length, 2),
                      "fixed": fixed, "depth_guessed": bool(guessed), "fit_px": round(fit_px, 1), "contrast": round(contrast, 3), "from": c["start"], "to": c["end"]})
        lines.append((Q.copy(), int(np.ceil(2.6 * sigma)) + 1)); cv2.polylines(check, [Q.astype(np.int32)], False, (0, 255, 255) if not guessed else (0, 160, 255), 2)
        cv2.putText(check, str(len(spans) - 1), tuple(Q[N // 2].astype(int) + [0, -14]), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
    # The cable's look is not modelled, it is lifted. For every pixel near a cable:
    #   behind   what is behind the cable there: a blend of the picture on its two sides, straight across it
    #   core     the cable's own colour at that place along it: the darkest point across it
    #   cover    how much of the pixel the cable covers: (behind - picture) / (behind - core), 0..1
    # so picture = behind * (1 - cover) + core * cover, and drawing the cable back over "behind" with that cover gives the
    # photograph again, whatever the cable's width, softness, kinks or clamps. Only pixels the cable covers are changed
    # (to "behind"); the rest of the picture is not touched. The cover is stored straightened, one strip per cable
    # (bundle/cables.png), and the browser lays each strip along the cable where the wind has it.
    lw3 = lw; q = [cv2.IMWRITE_JPEG_QUALITY, 93, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    orig = {"base": base.astype(np.float32), "light_wall": wall.astype(np.float32), "light_far": far.astype(np.float32)}; tot = sum(orig.values())
    behind = {n: v.copy() for n, v in orig.items()}; cover = np.zeros((H, W), np.float32); core_img = {n: np.zeros((H, W, 3), np.float32) for n in orig}; mask = np.zeros((H, W), bool)
    fadew = np.zeros((H, W), np.float32); owner = np.full((H, W), -1, np.int32); su = np.zeros((H, W), np.float32); sv = np.zeros((H, W), np.float32)
    SS = 2; PAD = 8 * SS; strips, y0 = [], PAD; soft = {n: cv2.GaussianBlur(v, (0, 0), 1.0) for n, v in orig.items()}
    for si, (Q, hw) in enumerate(lines):
        hw = hw + 2; s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]); Ls = int(s_[-1]) * SS; t = (np.arange(Ls, dtype=np.float32) + 0.5) / SS   # SS strip samples per picture pixel, along and across
        D = np.stack([np.interp(t, s_, Q[:, 0]), np.interp(t, s_, Q[:, 1])], 1); T = np.gradient(D, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6; Nm = np.stack([-T[:, 1], T[:, 0]], 1)
        d = np.arange(-hw * SS, hw * SS + 1, dtype=np.float32) / SS; X = (D[:, None, 0] + Nm[:, None, 0] * d).astype(np.float32); Y = (D[:, None, 1] + Nm[:, None, 1] * d).astype(np.float32)   # (Ls, Wd): the strip's grid in the picture
        grab = lambda im, x=X, y=Y: cv2.remap(im, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        w = ((d + hw) / (2 * hw))[None, :, None]
        side = lambda im, sgn: cv2.remap(im, (D[:, 0] + sgn * Nm[:, 0] * (hw + 2.5)).astype(np.float32)[:, None], (D[:, 1] + sgn * Nm[:, 1] * (hw + 2.5)).astype(np.float32)[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        bh = {n: side(soft[n], -1) * (1 - w) + side(soft[n], 1) * w for n in orig}        # behind, on the strip
        og = {n: grab(orig[n]) for n in orig}; ot = sum(og.values()) @ lw3; bt = sum(bh.values()) @ lw3
        k = cv2.GaussianBlur(ot, (1, 0), 0.01, sigmaY=4 * SS).argmin(1)                         # where across the strip the cable is darkest, at each place along it
        k = np.clip(np.round(cv2.GaussianBlur(k.astype(np.float32)[:, None], (1, 0), 0.01, sigmaY=6 * SS)[:, 0]).astype(int), 1, len(d) - 2)
        core = {n: cv2.GaussianBlur(og[n][np.arange(Ls), k], (1, 0), 0.01, sigmaY=5 * SS).reshape(Ls, 3) for n in orig}; ct = sum(core.values()) @ lw3
        fade = np.clip((hw - np.abs(d)) / 1.5, 0, 1)[None] * np.clip(np.minimum(t, Ls / SS - t) / 6, 0, 1)[:, None]   # nothing at the strip's rim; in over a few pixels at each end, into the stub left in the picture
        # Back to the picture's grid: each strip sample writes its nearest pixel (the strip is sampled twice as finely as the picture so none is missed).
        tf = np.arange(0, Ls / SS - 0.25, 0.5, dtype=np.float32); df = np.arange(-hw, hw + 0.25, 0.5, dtype=np.float32)      # in picture pixels along and across
        Df = np.stack([np.interp(tf, s_, Q[:, 0]), np.interp(tf, s_, Q[:, 1])], 1); Tf = np.gradient(Df, axis=0); Tf /= np.linalg.norm(Tf, axis=1, keepdims=True) + 1e-6; Nf = np.stack([-Tf[:, 1], Tf[:, 0]], 1)
        Xi = np.clip(np.round(Df[:, None, 0] + Nf[:, None, 0] * df), 0, W - 1).astype(int); Yi = np.clip(np.round(Df[:, None, 1] + Nf[:, None, 1] * df), 0, H - 1).astype(int)
        # Each written pixel's own place on the strip (its centre, not the sample that reached it: they differ by up to a third of a pixel, which matters at a cable's edge).
        ox = Xi - (Df[:, None, 0] + Nf[:, None, 0] * df); oy = Yi - (Df[:, None, 1] + Nf[:, None, 1] * df)
        us = (((tf[:, None] + ox * Tf[:, None, 0] + oy * Tf[:, None, 1]) * SS) - 0.5).astype(np.float32); vs = ((df[None] + ox * Nf[:, None, 0] + oy * Nf[:, None, 1] + hw) * SS).astype(np.float32)
        up = lambda a: cv2.remap(a.astype(np.float32), vs, us, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)      # strip (rows along, columns across) at the fine samples
        # Cover is worked out at each pixel from that pixel's own value, so behind * (1 - cover) + core * cover is the pixel again.
        bf = {n: up(bh[n]) for n in orig}; cfine = {n: np.broadcast_to(core[n][np.clip((tf * SS).astype(int), 0, Ls - 1)][:, None], bf[n].shape) for n in orig}
        btf = sum(bf.values()) @ lw3; ctf = sum(cfine.values()) @ lw3; otf = (tot @ lw3)[Yi, Xi]; ff = up(fade)
        cf = np.clip((btf - otf) / np.maximum(btf - ctf, 1e-3), 0, 1) * (btf - ctf > 0.004); cf = cf * np.clip((cf - 0.03) / 0.06, 0, 1) * (ff > 0)     # grain is not cable
        new = (cf > 0.02) & (cf * ff >= cover[Yi, Xi] * fadew[Yi, Xi])                         # where two cables' strips overlap, the one that covers more owns the pixel
        cover[Yi[new], Xi[new]] = cf[new]; fadew[Yi[new], Xi[new]] = ff[new]; mask[Yi[new], Xi[new]] = True; owner[Yi[new], Xi[new]] = si; su[Yi[new], Xi[new]] = us[new]; sv[Yi[new], Xi[new]] = vs[new]
        for n in orig: behind[n][Yi[new], Xi[new]] = bf[n][new]; core_img[n][Yi[new], Xi[new]] = cfine[n][new]
        strips.append({"y0": y0, "rows": len(d), "len": Ls, "half_width_px": hw, "grid": (X, Y), "core": core, "Q": Q}); y0 += len(d) + PAD
    # The layers the browser lights: "behind" where a cable covers, the picture everywhere else.
    enc = {"base": lambda v: np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055), "light_wall": lambda v: np.clip(v, 0, None) ** (1 / g), "light_far": lambda v: np.clip(v, 0, None) ** (1 / g)}
    painted = {}
    for n in orig:
        im = cv2.imread(str(keep / f"{n}.jpg"))
        if im.shape[:2] != (H, W): im = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
        # What goes under the drawn cable must give the picture back when the cable is laid over it with its (faded)
        # cover: under * (1 - c) + core * c = picture, so under = (picture - core * c) / (1 - c). Where the cover is
        # full that is "behind"; where it has faded toward an end it tends to the picture itself, so there is no seam.
        cfd = (cover * fadew)[..., None]; under = np.where(cfd < 0.9, (orig[n] - core_img[n] * cfd) / np.maximum(1 - cfd, 0.1), behind[n])
        lo_, hi2 = np.minimum(orig[n], behind[n]), np.maximum(orig[n], behind[n]); painted[n] = np.where(mask[..., None], np.clip(under, lo_, hi2), orig[n])
        im[mask] = (np.clip(enc[n](painted[n][mask]), 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8); cv2.imwrite(str(sd / f"bundle/{n}.jpg"), im, q)
    # The same for the depth the snow and fog use: the depth read drew the upper cables as solid lines in the sky, and a
    # cable that now moves must not leave a still, invisible one behind.
    dp = cv2.imread(str(sd / "bundle/depth.png"), 0); dm = cv2.dilate(cv2.resize(mask.astype(np.uint8) * 255, dp.shape[::-1], interpolation=cv2.INTER_AREA), np.ones((5, 5), np.uint8)) > 0
    if not (keep / "depth.png").exists() or fresh: cv2.imwrite(str(keep / "depth.png"), dp)
    dp = cv2.imread(str(keep / "depth.png"), 0); opened = cv2.morphologyEx(dp, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)); dp[dm] = opened[dm]   # thin near things on a far ground go
    # The stretches that stay in the picture (stubs at the pole, a cable with no free stretch) are too thin for the
    # depth read, which gives them the sky's distance: the fog then treats a cable 15 m away as 90 m away and, when the
    # air clears, pushes it to black. They get the distance of the fitted curve.
    sx, sy = dp.shape[1] / W, dp.shape[0] / H
    for Qs, zs in stays:
        for a in range(len(Qs) - 1):
            val = int(round(255 * B["depth_near_m"] / max(float(zs[a] + zs[a + 1]) / 2, B["depth_near_m"]))); line = np.zeros_like(dp)
            cv2.line(line, (int(round(Qs[a, 0] * sx)), int(round(Qs[a, 1] * sy))), (int(round(Qs[a + 1, 0] * sx)), int(round(Qs[a + 1, 1] * sy))), 255, max(2, int(round(5 * sx))))
            dp[(line > 0) & (dp < val)] = val
    # Everything else that is thin and dark against the sky (insulators, brackets, the steps on the pole, a cable's last
    # few pixels at a fixing) is in the same position: the depth read has only sky there. Each such pixel takes the
    # distance of the nearest thing that has one, which is what it is fixed to.
    tot_s = cv2.resize((painted["base"] + painted["light_wall"] + painted["light_far"]).astype(np.float32) @ lw, dp.shape[::-1], interpolation=cv2.INTER_AREA)
    around = cv2.medianBlur((np.clip(tot_s, 0, 1) ** 0.5 * 255).astype(np.uint8), 41).astype(np.float32) / 255
    sky = dp < 8; thin = sky & (np.clip(tot_s, 0, 1) ** 0.5 < 0.88 * around); thin = cv2.dilate(thin.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    _, lab = cv2.distanceTransformWithLabels(sky.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); lut = np.zeros(lab.max() + 1, np.uint8); lut[lab[~sky]] = dp[~sky]
    fill = thin & sky; dp[fill] = lut[lab[fill]]; thin_share = round(float(fill.mean()), 5)
    cv2.imwrite(str(sd / "bundle/depth.png"), dp)
    # Atlas of the strips, and the check: draw every cable back at rest and compare with the picture.
    AW = max(st["len"] for st in strips) if strips else 1; atlas = np.zeros((y0, AW), np.uint8)
    for st, sp in zip(strips, spans):
        mine = np.where(owner == strips.index(st), cover * fadew, 0).astype(np.float32)            # this cable's cover in the picture, read off along its strip
        st["cov"] = cv2.remap(mine, st["grid"][0], st["grid"][1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        atlas[st["y0"]:st["y0"] + st["rows"], :st["len"]] = (st["cov"].T * 255 + 0.5).astype(np.uint8)
        idx = np.clip(np.round(np.linspace(0, st["len"] - 1, N)).astype(int), 0, st["len"] - 1)
        sp["base"], sp["wall"], sp["far"] = (np.round(st["core"][n][idx], 4).tolist() for n in ("base", "light_wall", "light_far"))
        sp["strip"] = {k_: st[k_] for k_ in ("y0", "rows", "len", "half_width_px")}
    cv2.imwrite(str(sd / "bundle/cables.png"), atlas)
    srgb_ = lambda v: np.where(v <= 0.0031308, v * 12.92, 1.055 * np.clip(v, 0, None) ** (1 / 2.4) - 0.055)
    # Drawn back the way the browser does it: the cover read from the strip (not the exact one), over the painted layers.
    back_cov = np.zeros((H, W), np.float32)
    for i, st in enumerate(strips):
        m_ = owner == i; ys, xs = np.nonzero(m_)
        if len(ys): back_cov[ys, xs] = cv2.remap(st["cov"], sv[ys, xs][None], su[ys, xs][None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)[0]
    recon = sum(painted[n] * (1 - back_cov[..., None]) + core_img[n] * back_cov[..., None] for n in orig)
    diff = np.abs(srgb_(np.clip(recon, 0, 1)) - srgb_(np.clip(tot, 0, 1))).max(-1) * 255
    back = {"rms_levels": round(float(np.sqrt((diff[mask] ** 2).mean())), 2) if mask.any() else 0.0, "p99_levels": round(float(np.percentile(diff[mask], 99)), 1) if mask.any() else 0.0, "max_levels": round(float(diff[mask].max()), 1) if mask.any() else 0.0}
    lumd = np.abs(srgb_(np.clip(recon @ lw3, 0, 1)) - srgb_(np.clip(tot @ lw3, 0, 1))) * 255
    back["brightness_only_rms"] = round(float(np.sqrt((lumd[mask] ** 2).mean())), 2)
    back["per_cable_rms"] = [round(float(np.sqrt((diff[owner == i] ** 2).mean())), 2) if (owner == i).any() else None for i in range(len(strips))]
    exact = sum(painted[n] * (1 - (cover * fadew)[..., None]) + core_img[n] * (cover * fadew)[..., None] for n in orig)   # with the cover as worked out, before it went through the strip
    dex = np.abs(srgb_(np.clip(exact, 0, 1)) - srgb_(np.clip(tot, 0, 1))).max(-1) * 255
    back["full_cover_rms"] = round(float(np.sqrt((diff[mask & (fadew > 0.99)] ** 2).mean())), 2); back["exact_cover_rms"] = round(float(np.sqrt((dex[mask] ** 2).mean())), 2)
    # Proof to look at: around each cable's two ends and its middle, at 4x: the picture, the picture without the cable, the cable drawn back.
    tiles = []
    for st in strips:
        for f in (0.03, 0.5, 0.97):
            cx, cy = st["Q"][int(f * (N - 1))].astype(int); x0_, y0_ = int(np.clip(cx - 60, 0, W - 120)), int(np.clip(cy - 40, 0, H - 80)); sl = (slice(y0_, y0_ + 80), slice(x0_, x0_ + 120))
            row = [srgb_(np.clip(v[sl], 0, 1)) for v in (tot, sum(painted.values()), recon)]
            tiles.append(cv2.resize((np.hstack(row) * 255).astype(np.uint8)[..., ::-1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))
    if tiles: cv2.imwrite(str(sd / "proxy/cables_roundtrip.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(str(sd / "proxy/cables_check.jpg"), cv2.resize(check, (W // 2, H // 2), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
    B["cables"] = {"points": N, "plate_width_px": W, "spans": spans, "painted_out_share": round(float(mask.mean()), 4), "thin_things_given_depth_share": thin_share, "strips": {"file": "cables.png", "size": [int(AW), int(y0)], "per_plate_px": SS}, "drawn_back_error": back}
    (sd / "bundle/bundle.json").write_text(json.dumps(B, indent=1))
    print("RESULT", json.dumps({"found": len(found), "kept": len(spans), "drawn_back_error": back, "spans": [{k: s[k] for k in ("from", "to", "length_m", "sag_m", "diameter_m", "sigma_plate_px", "fit_px", "fixed", "depth_guessed")} for s in spans]}))


if __name__ == "__main__":
    # the worker calls: cables.py <scene_dir> build      (harness/scene py puts the scene first)
    a = sys.argv[1:]; cmd = next((x for x in a if x in ("find", "build")), "build"); sd = Path(next(x for x in a if x not in ("find", "build"))).resolve()
    find(sd) if cmd == "find" else build(sd)
