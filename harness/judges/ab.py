"""Side-by-side judge: the same moments drawn by two versions of the stream. For each pair a vision model is asked
which of the two is more likely to be a real photograph, and why. Far more sensitive than the blind panel for
deciding whether one change helped; it says nothing about how far from real either version is.

Runs on this machine:  uv run --with anthropic harness/judges/ab.py <scene_dir> <frames_A> <frames_B> [pairs=6]
(frame folders under <scene_dir>/score/). Prints and writes score/ab.json: B's win share (0.5 = no difference).
"""
import base64, json, random, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic
sys.path.insert(0, str(Path(__file__).parent)); from blind import load_env, MODEL

PROMPT = """Here are two images of the same scene. They differ in how they were produced or processed. Exactly one question: \
which of the two is more likely to be an unedited photograph from a real camera?

Compare them closely where they differ: fine texture, edges, noise and grain, how lamps and their glow look, fog, wires \
and other thin structures, anything that looks painted, smeared, pasted on or physically wrong.

Answer with the image you find more photographic, how confident you are, and the specific differences that decided it."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["more_real", "confidence", "reasons"],
          "properties": {"more_real": {"type": "string", "enum": ["first", "second", "no difference"]}, "confidence": {"type": "integer", "description": "50 to 100"},
                         "reasons": {"type": "array", "items": {"type": "string"}}}}

def jpg(p, tmp):
    o = Path(tmp) / f"{random.getrandbits(48):012x}.jpg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-vf", "scale=1568:-2", "-q:v", "2", "-map_metadata", "-1", str(o)], check=True)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(o.read_bytes()).decode()}}

if __name__ == "__main__":
    load_env(); sd = Path(sys.argv[1]).resolve(); A, B = sd / "score" / sys.argv[2], sd / "score" / sys.argv[3]; k = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    names = sorted(p.name for p in A.glob("*.png") if (B / p.name).exists()); names = names[:: max(1, len(names) // k)][:k]
    rng = random.Random(11); client = anthropic.Anthropic()
    def one(name, tmp):
        b_first = rng.random() < 0.5; pair = [jpg((B if b_first else A) / name, tmp), jpg((A if b_first else B) / name, tmp)]
        r = client.beta.messages.create(model=MODEL, max_tokens=16000, thinking={"type": "adaptive"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}}, messages=[{"role": "user", "content": pair + [{"type": "text", "text": PROMPT}]}])
        a = json.loads(next(b.text for b in r.content if b.type == "text"))
        win = 0.5 if a["more_real"] == "no difference" else float((a["more_real"] == "first") == b_first)
        return {"frame": name, "b_wins": win, "confidence": a["confidence"], "reasons": a["reasons"]}
    with tempfile.TemporaryDirectory() as tmp:
        order = [(n, rng.random()) for n in names]
        with ThreadPoolExecutor(6) as ex: rows = list(ex.map(lambda n: one(n, tmp), names))
    out = {"judge": "ab", "a": sys.argv[2], "b": sys.argv[3], "b_win_share": round(sum(r["b_wins"] for r in rows) / len(rows), 3), "pairs": len(rows), "rows": rows}
    (sd / "score/ab.json").write_text(json.dumps(out, indent=1)); print(json.dumps({k2: out[k2] for k2 in ("judge", "a", "b", "b_win_share", "pairs")}))
