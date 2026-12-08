"""Twins: image models draw repeated things (two shutters, two window grilles) as copies of each other. Real pairs
are never copies: one hangs lower, one has a dent, a stain, a bent bar. This judge finds the repeated elements in a
picture and scores how individually different each pair is, two ways:

  look     a vision model sees the two crops side by side and rates how different they are as objects (0 to 100)
  match    the two crops are aligned and their fine detail is correlated (1 = pixel copies)

Run it on real photographs too: their scores say what "different enough" is.

    uv run --with anthropic --with opencv-python-headless --with numpy harness/judges/twins.py <image> [<image> ...]
    ... twins.py --scene <scene_dir>      judges plate/plate_hi.jpg (or plate.jpg), writes score/twins.json and score/twins/
"""
import base64, json, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import anthropic, cv2, numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = "claude-opus-5-5"
FIND = """Find the repeated architectural elements in this picture: things that occur two or more times as the same kind \
of object at a similar size and angle, such as a pair of roller shutters, windows with the same grille, matching doors, \
identical lamps. Only elements seen clearly enough to compare, each at least 3% of the frame wide. Group them by kind.

For each element give a tight box as fractions of the picture: x0, y0 (top left) and x1, y1 (bottom right), 0 to 1."""
FIND_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["groups"], "properties": {"groups": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["kind", "boxes"], "properties": {
        "kind": {"type": "string"},
        "boxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}, "description": "x0, y0, x1, y1"}}}}}}}
LOOK = """These two crops show two elements of the same kind ({kind}) from one picture. Compare them as physical objects.

Two real objects of the same model are never the same: they are worn, stained, dented, repaired, hung and aligned \
differently, and each sits in its own patch of wall. Copies made by an image generator repeat the same slat pattern, \
the same ornament, the same proportions and often the same marks.

Ignore differences that come only from lighting, fog or viewing angle. Rate how individually different the two objects \
are: 0 means one is a copy of the other, 50 means the same model with clear individual wear, 100 means plainly two \
different objects. List the individual differences you can actually see, and the things that are suspiciously the same."""
LOOK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["difference", "differences", "same"], "properties": {
    "difference": {"type": "integer", "description": "0 to 100"},
    "differences": {"type": "array", "items": {"type": "string"}}, "same": {"type": "array", "items": {"type": "string"}}}}


def load_env():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def b64(img, q=92): return base64.standard_b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()).decode()
def pic(img): return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(img)}}


def ask(client, content, schema):
    r = client.beta.messages.create(
        model=MODEL, max_tokens=16000, thinking={"type": "adaptive"}, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}}, messages=[{"role": "user", "content": content}])
    if r.stop_reason == "refusal": return None
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def crop(img, box, pad=0.12):
    H, W = img.shape[:2]; x0, y0, x1, y1 = box; px, py = (x1 - x0) * pad, (y1 - y0) * pad
    a, b, c, d = [int(round(v)) for v in (max(0, x0 - px) * W, max(0, y0 - py) * H, min(1, x1 + px) * W, min(1, y1 + py) * H)]
    return img[b:d, a:c]


def match(a, b, n=256):
    """Correlation of fine detail after the best alignment (shift, scale, shear). 1 = the same pixels."""
    g = lambda x: cv2.resize(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    hp = lambda x, s: x - cv2.GaussianBlur(x, (0, 0), s)
    A, B = g(a), g(b); warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(cv2.GaussianBlur(hp(A, 12), (0, 0), 2), cv2.GaussianBlur(hp(B, 12), (0, 0), 2), warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), None, 5)
        B = cv2.warpAffine(B, warp, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    except cv2.error: pass
    m = slice(n // 8, -n // 8); a2, b2 = hp(A, 4)[m, m], hp(B, 4)[m, m]
    return round(float((a2 * b2).sum() / (np.sqrt((a2 ** 2).sum() * (b2 ** 2).sum()) + 1e-9)), 3)


def judge(client, path, sheet_dir=None):
    img = cv2.imread(str(path)); H, W = img.shape[:2]
    found = ask(client, [pic(cv2.resize(img, (1568, round(1568 * H / W)), interpolation=cv2.INTER_AREA)), {"type": "text", "text": FIND}], FIND_SCHEMA) or {"groups": []}
    jobs = []
    for g in found["groups"]:
        boxes = [b for b in g["boxes"] if len(b) == 4 and b[2] > b[0] and b[3] > b[1]][:4]
        jobs += [(g["kind"], boxes[i], boxes[j]) for i in range(len(boxes)) for j in range(i + 1, len(boxes))]
    def one(job):
        kind, ba, bb = job; a, b = crop(img, ba), crop(img, bb)
        if min(a.shape[:2] + b.shape[:2]) < 24: return None
        def fit(x):
            s = min(768 / x.shape[0], 1568 / x.shape[1])
            return cv2.resize(x, (max(1, round(x.shape[1] * s)), max(1, round(x.shape[0] * s))), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        fa, fb = fit(a), fit(b)
        r = ask(client, [pic(fa), pic(fb), {"type": "text", "text": LOOK.format(kind=kind)}], LOOK_SCHEMA) or {}
        hh = max(fa.shape[0], fb.shape[0])
        pad_h = lambda im: cv2.copyMakeBorder(im, 0, hh - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        return {"kind": kind, "a": ba, "b": bb, "match": match(a, b), **r, "_sheet": np.hstack([pad_h(fa), np.full((hh, 12, 3), 255, np.uint8), pad_h(fb)])}
    with ThreadPoolExecutor(6) as ex: pairs = [p for p in ex.map(one, jobs) if p]
    for i, p in enumerate(pairs):
        s = p.pop("_sheet")
        if sheet_dir: sheet_dir.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(sheet_dir / f"pair_{i}.jpg"), s, [cv2.IMWRITE_JPEG_QUALITY, 88])
    d = [p["difference"] for p in pairs if "difference" in p]
    return {"file": str(path), "pairs": pairs, "least_different": min(d) if d else None, "highest_match": max((p["match"] for p in pairs), default=None)}


if __name__ == "__main__":
    load_env(); client = anthropic.Anthropic(); a = sys.argv[1:]
    if a[0] == "--scene":
        sd = Path(a[1]).resolve(); p = sd / "plate/plate_hi.jpg"; p = p if p.exists() else sd / "plate/plate.jpg"
        out = {"judge": "twins", **judge(client, p, sd / "score/twins")}
        (sd / "score/twins.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({"judge": "twins", "least_different": out["least_different"], "highest_match": out["highest_match"],
                          "pairs": [[p["kind"], p.get("difference"), p["match"]] for p in out["pairs"]]}))
    else:
        for f in a:
            r = judge(client, Path(f)); print(json.dumps({"file": Path(f).name, "least_different": r["least_different"], "highest_match": r["highest_match"],
                                                          "pairs": [[p["kind"], p.get("difference"), p["match"]] for p in r["pairs"]]}), flush=True)
