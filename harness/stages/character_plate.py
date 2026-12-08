"""Generate studio neutral-lit A-pose photographic reference plates for 3D PBR character reconstruction.

Runs locally (uses GEMINI_API_KEY in .env):
    python3 harness/stages/character_plate.py <scene_dir> <actor_id> [n=4]
Writes <scene_dir>/actors/<actor_id>/plates/apose_<i>.png
"""
import base64, json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "gemini-3-pro-image"

DEFAULT_PROMPT = """Full-body studio reference photograph of an authentic older Eastern European / Anatolian village woman in her mid-60s, standing upright in a clean symmetric A-pose for 3D photogrammetry and PBR scanning.

Pose & framing (CRITICAL):
- Full head-to-toe body completely visible, centered vertically with generous clean margin above her head and below her boots.
- Standing straight, facing directly toward the camera (front orthographic-like view, 85mm lens, minimal perspective distortion).
- Clean symmetric A-pose: both arms relaxed straight down and angled outward ~35 degrees clear away from her coat torso, fingers relaxed and slightly separated, hands clearly visible (NOT in pockets, NOT crossed, NOT touching her coat).
- Feet shoulder-width apart, flat on the floor, toes pointing forward.

Appearance & realistic winter wardrobe (every material tactile and worn, zero CG smoothness):
- Authentic weathered face of a 65-year-old woman with natural wrinkles, calm slightly serious expression, realistic skin texture.
- Hand-knitted dark muted burgundy-plum patterned wool headscarf/shawl wrapped cleanly around her head (framing her face naturally) and draped neatly over her shoulders and upper chest.
- Heavy tailored weathered taupe-gray herringbone melton wool winter overcoat reaching mid-calf, with real structured lapels, stitched seams, dark horn buttons, subtle fabric waist belt, and slightly worn cuffs.
- Dark charcoal wool skirt hem visible beneath the coat, dark thick winter tights/socks, and sturdy worn dark brown-black stitched leather winter ankle boots with lugged rubber soles.

Lighting & background (CRITICAL for de-lit PBR albedo):
- Solid pure uniform neutral mid-light gray seamless studio backdrop (#c8c8c8) with NO floor seam, NO cast shadows, NO reflections, NO vignette.
- Completely flat, shadowless, 360-degree diffuse overcast studio softbox lighting (neutral 5600K white) so every surface shows true unlit albedo, wool weave, knit texture, leather grain, and skin pores with zero harsh highlights or dark directional shadows.
- Ultra-sharp documentary studio photography, 85mm f/11 deep focus, tack-sharp head to toe. No text, no watermark, no props, no snow, no extra people."""


def call(parts, aspect="3:4"):
    key = None
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            key = line.split("=", 1)[1].strip().strip('"')
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing in .env")
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect, "imageSize": "2K"},
        },
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=600))
    for p in r["candidates"][0]["content"]["parts"]:
        d = p.get("inlineData") or p.get("inline_data")
        if d:
            return base64.b64decode(d["data"]), d.get("mimeType") or d.get("mime_type")
    raise RuntimeError(json.dumps(r)[:400])


if __name__ == "__main__":
    sd = Path(sys.argv[1])
    actor_id = sys.argv[2] if len(sys.argv) > 2 else "aunt_walker"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    prompt = os.environ.get("CHAR_PROMPT", DEFAULT_PROMPT)
    out = sd / "actors" / actor_id / "plates"
    out.mkdir(parents=True, exist_ok=True)

    def one(i):
        try:
            data, mime = call([{"text": prompt}])
            ext = "png" if "png" in mime else "jpg"
            f = out / f"apose_{i}.{ext}"
            f.write_bytes(data)
            return str(f)
        except Exception as e:
            return f"failed_{i}: {e}"

    with ThreadPoolExecutor(min(n, 4)) as ex:
        print("\n".join(ex.map(one, range(n))))
