"""Plate detail pass: ask Nano Banana Pro (called directly, 4K output) for the same photograph with true fine
detail, to be area-downsampled afterwards. Twice the pixels we show means the model's 2.5 px dot pattern and its
softness fall below what reaches the screen.

Runs on this machine (needs GEMINI_API_KEY in .env):
    python3 harness/stages/plate_detail.py <scene_dir> <input.jpg> <out_prefix> [n=2] [second_reference.jpg]
writes <scene_dir>/plate/detail/<out_prefix>_<i>.png
"""
import base64, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "gemini-3-pro-image"
PROMPT = """This photograph has been over-smoothed by noise reduction and has lost its fine detail. Produce the same \
photograph as the camera's original high-resolution file.

Keep everything where it is, aligned with the input: the framing, every building, window, shutter, lamp, pole and cable, \
the fog, the snow, the colours and the exposure. Do not add, remove or move anything. Do not change the mood or the grade.

Restore what a sharp lens would have recorded: rough plaster with real cracks, stains and peeling paint that resolve into \
material; individual roof tiles; crisp shutter slats and window bars with even spacing; granular trampled snow with clear \
ruts and footprints; thin clean cables that visibly attach at the pole's insulators and at wall brackets; a far building \
with a definite roofline, softened only by fog.

No film grain, no noise, no sharpening halos, no painterly or airbrushed surfaces."""


def call(parts):
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="): key = line.split("=", 1)[1].strip().strip('"')
    body = {"contents": [{"parts": parts}], "generationConfig": {"responseModalities": ["IMAGE"], "imageConfig": {"aspectRatio": "16:9", "imageSize": "4K"}}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent", data=json.dumps(body).encode(),
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    for p in r["candidates"][0]["content"]["parts"]:
        d = p.get("inlineData") or p.get("inline_data")
        if d: return base64.b64decode(d["data"]), d.get("mimeType") or d.get("mime_type")
    raise RuntimeError(json.dumps(r)[:400])


if __name__ == "__main__":
    sd, src, prefix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    img = lambda p: {"inline_data": {"mime_type": "image/png" if str(p).endswith(".png") else "image/jpeg", "data": base64.b64encode(Path(p).read_bytes()).decode()}}
    parts = [img(src)] + ([img(sys.argv[5])] if len(sys.argv) > 5 else []) + [{"text": os.environ.get("PLATE_PROMPT", PROMPT)}]
    out = sd / "plate/detail"; out.mkdir(parents=True, exist_ok=True)
    def one(i):
        try:
            data, mime = call(parts); f = out / f"{prefix}_{i}.{'png' if 'png' in mime else 'jpg'}"; f.write_bytes(data); return str(f)
        except Exception as e: return f"failed: {e}"
    with ThreadPoolExecutor(4) as ex: print("\n".join(ex.map(one, range(n))))
