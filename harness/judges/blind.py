"""Blind panel: a vision model is shown one picture at a time, with no idea where it came from, and asked whether it
is a real photograph. The same question goes to real night photographs and to known generated pictures, so the
answers for the stream's frames can be read against both. This is the held-out judge: loops do not tune against it.

Runs on this machine (it needs the API key in .env):
    uv run --with anthropic harness/judges/blind.py <scene_dir> [frames_subdir=frames_long] [n_real=16]
writes <scene_dir>/score/blind.json and prints one summary line.
"""
import base64, json, os, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic

ROOT = Path(__file__).resolve().parents[2]
MODEL = "claude-opus-5-5"
PROMPT = """You are looking at one image. Decide whether it is a photograph that came out of a real camera, or whether it \
was made or substantially altered by an image generator or a 3D renderer.

Look closely before answering: at fine texture, at edges, at how light falls and what it should and should not reach, \
at noise and grain, at lettering, wires, railings, window bars and other fine regular structures, at reflections and \
shadows, and at whether the place is physically plausible.

Give the probability that it is a real photograph, and the specific things you saw that pushed you either way. Say where \
in the frame each one is. If nothing looks wrong, say so; do not invent problems."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["probability_real", "verdict", "tells_fake", "tells_real"],
          "properties": {"probability_real": {"type": "integer", "description": "0 to 100"},
                         "verdict": {"type": "string", "enum": ["real photograph", "generated or rendered", "cannot tell"]},
                         "tells_fake": {"type": "array", "items": {"type": "string"}, "description": "what looks generated or rendered, with where"},
                         "tells_real": {"type": "array", "items": {"type": "string"}, "description": "what looks like a real camera, with where"}}}


def load_env():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def small(path, tmp):
    """A 1568 px wide JPEG copy, with no metadata, under a name that says nothing."""
    out = Path(tmp) / f"{random.getrandbits(48):012x}.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-vf", "scale=1568:-2", "-q:v", "2", "-map_metadata", "-1", str(out)], check=True)
    return base64.standard_b64encode(out.read_bytes()).decode()


def ask(client, data):
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, thinking={"type": "adaptive"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}, {"type": "text", "text": PROMPT}]}])
    if r.stop_reason == "refusal": return {"error": "refusal"}
    return json.loads(next(b.text for b in r.content if b.type == "text"))


if __name__ == "__main__":
    load_env()
    sd = Path(sys.argv[1]).resolve(); sub = sys.argv[2] if len(sys.argv) > 2 else "frames_long"; n_real = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    rng = random.Random(7)
    frames = sorted((sd / "score" / sub).glob("*.[pj][np]g")); ours = frames if os.environ.get("BLIND_ALL") or len(frames) < 3 else [frames[0], frames[len(frames) // 2], frames[-1]]
    real = rng.sample(sorted((ROOT / "refs/real_night").glob("*.jpg")), n_real)
    gen = sorted((ROOT / "refs/generated").glob("*.*"))
    items = [("ours", p) for p in ours] + [("real", p) for p in real] + [("generated", p) for p in gen]
    client = anthropic.Anthropic()
    with tempfile.TemporaryDirectory() as tmp:
        payload = [(kind, p, small(p, tmp)) for kind, p in items]
        with ThreadPoolExecutor(6) as ex: answers = list(ex.map(lambda it: ask(client, it[2]), payload))
    rows = [{"kind": k, "file": str(p.relative_to(ROOT)), **a} for (k, p, _), a in zip(payload, answers)]
    pr = lambda kind: [r["probability_real"] for r in rows if r["kind"] == kind and "probability_real" in r]
    mean = lambda x: round(sum(x) / len(x), 1) if x else None
    ours_p, real_p, gen_p = pr("ours"), pr("real"), pr("generated")
    out = {"judge": "blind", "model": MODEL, "ours_mean": mean(ours_p), "real_mean": mean(real_p), "generated_mean": mean(gen_p),
           "ours": ours_p, "real_sorted": sorted(real_p), "generated": gen_p,
           # Share of real photographs the panel trusted less than it trusted our frames: 50 would be "one of them".
           "ours_percentile_among_real": round(100 * sum(r < (mean(ours_p) or 0) for r in real_p) / max(len(real_p), 1), 1),
           "tells_fake_ours": sorted({t for r in rows if r["kind"] == "ours" for t in r.get("tells_fake", [])}), "rows": rows}
    (sd / "score").mkdir(exist_ok=True); (sd / "score/blind.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("judge", "ours_mean", "real_mean", "generated_mean", "ours_percentile_among_real", "ours")}))
