"""Motion judge: clips, not stills. Two readings, each taken the same way on the stream's clips and on real
locked-off night footage (refs/real_motion), so the stream's numbers are read against the real range.

  watch     a video model sees one clip, with no idea where it came from, and says whether it is real camera footage
            and what in the motion gave it away (the blind panel, for motion)
  measure   - the air: how much the large, soft structure of the picture changes over 1 frame and over 1 second
              (fog drifts: it changes over seconds and hardly at all from one frame to the next)
            - the flakes: bright specks that are in one frame and not in its neighbours: how many, how large, how
              long their streaks, how bright against what is behind, how aligned their directions

Runs on this machine (GEMINI_API_KEY in .env):
    uv run --with opencv-python-headless --with numpy harness/judges/motion.py <scene_dir> [watch|measure|both] [n_real=all]
reads <scene_dir>/score/clips/*.mp4, writes score/motion.json, prints one summary line.
"""
import base64, json, os, random, subprocess, sys, tempfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = os.environ.get("MOTION_MODEL", "gemini-3.1-pro-preview")
PROMPT = """You are looking at one short video clip from a camera that does not move. Decide whether it is footage that \
came out of a real camera, or whether it was made or substantially altered by a video or image generator, a 3D renderer \
or compositing (for example a still photograph with moving effects laid over it).

Watch the motion closely before answering: falling snow or rain (how flakes move, their size and blur with distance, \
whether near ones are out of focus, whether they pass behind things, how they catch light); fog and mist (how it \
drifts, whether it follows the street or slides flatly across the picture); lights (flicker, glow in the air); the \
sensor's noise; anything that repeats, loops, slides uniformly, or stays frozen when it should move.

Give the probability that it is real camera footage, and the specific things in the motion you saw that pushed you \
either way, with where in the frame and when. If nothing looks wrong, say so; do not invent problems."""
SCHEMA = {"type": "OBJECT", "required": ["probability_real", "verdict", "tells_fake", "tells_real"], "properties": {
    "probability_real": {"type": "INTEGER"}, "verdict": {"type": "STRING", "enum": ["real footage", "generated or composited", "cannot tell"]},
    "tells_fake": {"type": "ARRAY", "items": {"type": "STRING"}}, "tells_real": {"type": "ARRAY", "items": {"type": "STRING"}}}}


def key():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="): return line.split("=", 1)[1].strip().strip('"')


def watch(path, tmp):
    """The clip as the judge gets it: 8 seconds at most, 1280 wide, no sound, no metadata, a name that says nothing.
    The model is asked to look at 10 frames a second (its default is 1, at which everything slow looks frozen)."""
    f = Path(tmp) / f"{random.getrandbits(48):012x}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-t", "8", "-vf", "scale=1280:-2", "-an", "-map_metadata", "-1", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", str(f)], check=True)
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(f.read_bytes()).decode()}, "video_metadata": {"fps": 10}}, {"text": PROMPT}]}],
            "generationConfig": {"responseMimeType": "application/json", "responseSchema": SCHEMA}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent", data=json.dumps(body).encode(), headers={"x-goog-api-key": key(), "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            r = json.load(urllib.request.urlopen(req, timeout=600)); return json.loads(r["candidates"][0]["content"]["parts"][0]["text"])
        except Exception as e: err = str(e)[:200]
    return {"error": err}


def measure(path, seconds=6, width=1920):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30; frames = []
    while len(frames) < int(seconds * fps):
        ok, f = cap.read()
        if not ok: break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        frames.append(cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA) if g.shape[1] != width else g)
    if len(frames) < fps + 2: return {"error": "clip too short"}
    F = np.stack(frames); n = len(F); one = int(round(fps)); out = {"fps": round(fps, 2), "frames": n}
    # The air: structure larger than about 40 px, at quarter size.
    soft = np.stack([cv2.GaussianBlur(cv2.resize(f, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (0, 0), 5) for f in F])
    rms = lambda k: float(np.sqrt(np.mean((soft[k:] - soft[:-k]) ** 2) / 2))
    out["air_change_1_frame"] = round(rms(1), 3); out["air_change_1_second"] = round(rms(one), 3)
    out["air_frame_over_second"] = round(rms(1) / max(rms(one), 1e-6), 3)
    # The flakes: what one frame has that the median of it and its four neighbours has not.
    counts, areas, lengths, contrasts, angles, noise = [], [], [], [], [], []
    for t in range(2, n - 2, max(1, n // 40)):
        raw = F[t] - np.median(F[t - 2:t + 3], axis=0); noise.append(1.4826 * float(np.median(np.abs(raw - np.median(raw)))))
        # Flakes are found in a slightly blurred copy, so a grainy clip and a clean one are searched the same way.
        G = np.stack([cv2.GaussianBlur(f, (0, 0), 1.3) for f in F[t - 2:t + 3]]); r = G[2] - np.median(G, axis=0); sd = 1.4826 * np.median(np.abs(r - np.median(r))) + 0.25
        m = (r > 4.5 * sd).astype(np.uint8); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        counts.append((k - 1) / (F[t].size / 1e6))
        for j in range(1, min(k, 4000)):
            a = st[j, cv2.CC_STAT_AREA]
            if a < 2: continue
            w, h = st[j, cv2.CC_STAT_WIDTH], st[j, cv2.CC_STAT_HEIGHT]; ys, xs = np.nonzero(lab[st[j, 1]:st[j, 1] + h, st[j, 0]:st[j, 0] + w] == j)
            areas.append(a); lengths.append(float(np.hypot(w, h))); contrasts.append(float(r[st[j, 1]:st[j, 1] + h, st[j, 0]:st[j, 0] + w][ys, xs].max()))
            if a >= 6 and max(w, h) >= 4:
                mu = cv2.moments((lab[st[j, 1]:st[j, 1] + h, st[j, 0]:st[j, 0] + w] == j).astype(np.uint8)); angles.append(0.5 * np.arctan2(2 * mu["mu11"], mu["mu20"] - mu["mu02"]))
    q = lambda x, p: round(float(np.percentile(x, p)), 2) if len(x) else None
    out["noise_sd"] = round(float(np.median(noise)), 2)       # per-pixel, frame to frame: the grain as delivered
    out.update({"specks_per_megapixel": q(counts, 50), "speck_area_median": q(areas, 50), "speck_area_p90": q(areas, 90), "streak_length_median": q(lengths, 50),
                "streak_length_p90": q(lengths, 90), "speck_contrast_median": q(contrasts, 50), "speck_contrast_p90": q(contrasts, 90),
                # 1: every streak points the same way; 0: no common direction
                "streak_alignment": round(float(np.abs(np.mean(np.exp(2j * np.array(angles))))), 3) if len(angles) > 20 else None})
    return out


if __name__ == "__main__":
    sd = Path(sys.argv[1]).resolve(); what = sys.argv[2] if len(sys.argv) > 2 else "both"
    # Every folder refs/real_motion*/ is a set of real clips with its own manifest (kind per clip). The first set is
    # night snow close to lamps, fog and spindrift; real_motion_dusk is snowfall with the sky still lit, which is what
    # a dusk scene has to be compared with (a flake against a lit sky has a fraction of the contrast it has at night).
    man, real = {}, []
    for d in sorted(ROOT.glob("refs/real_motion*")):
        if (d / "manifest.json").exists(): man.update({m["file"]: m for m in json.loads((d / "manifest.json").read_text())})
        real += sorted(d.glob("*.mp4"))
    real = real[:int(sys.argv[3])] if len(sys.argv) > 3 else real
    items = [("ours", p) for p in sorted((sd / "score/clips").glob("*.mp4"))] + [("real", p) for p in real]
    rows = [{"kind": k, "file": p.name, "what": man.get(p.name, {}).get("kind")} for k, p in items]
    if what in ("watch", "both"):
        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as ex:
            for row, a in zip(rows, ex.map(lambda it: watch(it[1], tmp), items)): row["watch"] = a
    if what in ("measure", "both"):
        with ThreadPoolExecutor(4) as ex:
            for row, a in zip(rows, ex.map(lambda it: measure(it[1]), items)): row["measure"] = a
    pr = lambda kind: [r["watch"]["probability_real"] for r in rows if r["kind"] == kind and "probability_real" in r.get("watch", {})]
    mean = lambda x: round(sum(x) / len(x), 1) if x else None
    out = {"judge": "motion", "model": MODEL, "ours_mean": mean(pr("ours")), "real_mean": mean(pr("real")), "ours": {r["file"]: r["watch"].get("probability_real") for r in rows if r["kind"] == "ours" and "watch" in r},
           "real_sorted": sorted(pr("real")), "tells_fake_ours": sorted({t for r in rows if r["kind"] == "ours" for t in r.get("watch", {}).get("tells_fake", [])}), "rows": rows}
    if what in ("measure", "both"):
        keys = [k for k in next((r["measure"] for r in rows if "error" not in r.get("measure", {"error": 1})), {}) if k not in ("fps", "frames")]
        rng = {}
        for k in keys:
            v = [r["measure"][k] for r in rows if r["kind"] == "real" and r["measure"].get(k) is not None]
            if v: rng[k] = [round(min(v), 3), round(float(np.median(v)), 3), round(max(v), 3)]
        out["real_range_min_median_max"] = rng
        out["ours_measures"] = {r["file"]: r["measure"] for r in rows if r["kind"] == "ours"}
        # The same against one kind of real clip at a time. The pooled range above is wide (snow, fog and daytime
        # spindrift together), so a snow scene can sit inside it and still be outside what real snowfall looks like.
        by = {}
        for kind in sorted({r["what"] for r in rows if r["kind"] == "real" and r["what"]}):
            rk = {}
            for k in keys:
                v = [r["measure"][k] for r in rows if r["kind"] == "real" and r["what"] == kind and r["measure"].get(k) is not None]
                if v: rk[k] = [round(min(v), 3), round(float(np.median(v)), 3), round(max(v), 3)]
            by[kind] = {"clips": sum(1 for r in rows if r["kind"] == "real" and r["what"] == kind), "range_min_median_max": rk,
                        "ours_outside": {r["file"]: {k: r["measure"][k] for k in rk if r["measure"].get(k) is not None and not (rk[k][0] <= r["measure"][k] <= rk[k][2])} for r in rows if r["kind"] == "ours" and "error" not in r["measure"]}}
        out["by_kind"] = by
        # Which of our numbers fall outside everything the real clips showed.
        out["outside_real_range"] = {r["file"]: {k: r["measure"][k] for k in rng if r["measure"].get(k) is not None and not (rng[k][0] <= r["measure"][k] <= rng[k][2])} for r in rows if r["kind"] == "ours" and "error" not in r["measure"]}
    (sd / "score/motion.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out.get(k) for k in ("judge", "ours_mean", "real_mean", "ours", "real_sorted", "outside_real_range")} | {"outside_real_snow": out.get("by_kind", {}).get("snow", {}).get("ours_outside"), "outside_real_snow_dusk": out.get("by_kind", {}).get("snow_dusk", {}).get("ours_outside")}))
