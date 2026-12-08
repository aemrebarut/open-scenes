"""Regional repair of a plate: change one small area (for example, make two copied windows individually different)
and leave every other pixel exactly as it was, so the plate still has had one generative pass everywhere else.

The area is cut out as a 16:9 crop, sent to the image model with an instruction, and the answer is aligned,
tone-matched over large areas and pasted back under a soft mask that covers only the named boxes.

Runs on this machine (needs GEMINI_API_KEY in .env):
    uv run --with opencv-python-headless --with numpy harness/stages/plate_repair.py make  <scene_dir> <name> "<x0,y0,x1,y1;...>" "<instruction>" [n=3]
    uv run ...                                                        plate_repair.py apply <scene_dir> <name> <i> [<name> <i> ...]
Boxes are fractions of the plate (as the twins judge writes them). make writes plate/repair/<name>_<i>.jpg (the pasted
crop), <name>_sheet.jpg (before, then each candidate) and <name>.json. apply keeps the first plate as plate_hi_pre.jpg
and writes plate_hi.jpg and plate/repair_mask.png.

    uv run ...                                                        plate_repair.py irregular <scene_dir> "<x0,y0,x1,y1;...>" [seed=1] [amount=0.012]
For grilles, railings, slats: things made of many straight parallel members, which an image model draws dead straight
and evenly spaced. Asking the model to bend them gives caricature, so this is done by hand instead: inside each box
the picture is displaced sideways by a smooth seeded field, different from bar to bar and changing slowly along each
bar (so each gets its own small offset, lean and bow), and up or down by a field that changes slowly across (so a
cross bar sits a hair off level). The largest shift is `amount` of the box's width: about a centimetre on a
one-metre window. Run it after apply (apply rebuilds plate_hi.jpg from plate_hi_pre.jpg); it changes plate_hi.jpg in
place and adds its boxes to plate/repair_mask.png.
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from plate_detail import call

LEAD = """This is a crop from a real photograph of a village street at dusk in snow and fog. Return the same crop with one \
change, described below. Everything else stays exactly where it is and as it is: the framing, the wall, the plaster and \
its stains, the snow, the light and its colour, the fog, the softness of the lens. Do not sharpen, do not clean, do not \
add grain, do not change the exposure or the grade. The result must still read as the same photograph.

Keep the change small and quiet. Every surface keeps the colour and brightness it has now. Asking for wear does not mean \
damage: someone glancing at the picture should not notice anything, and someone comparing closely should find it.

The change: """


def plan(W, H, boxes, margin=0.5):
    """A 16:9 crop around the boxes, with room around them for context."""
    x0, y0 = min(b[0] for b in boxes) * W, min(b[1] for b in boxes) * H; x1, y1 = max(b[2] for b in boxes) * W, max(b[3] for b in boxes) * H
    w, h = (x1 - x0) * (1 + margin), (y1 - y0) * (1 + margin); w = max(w, h * 16 / 9); h = w * 9 / 16
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; w, h = int(round(w / 16)) * 16, int(round(w / 16)) * 9
    a, b = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return a, b, w, h


def mask_for(W, H, boxes, pad=0.14):
    m = np.zeros((H, W), np.float32)
    for x0, y0, x1, y1 in boxes:
        px, py = (x1 - x0) * pad * W, (y1 - y0) * pad * H
        m[int(max(0, y0 * H - py)):int(min(H, y1 * H + py)), int(max(0, x0 * W - px)):int(min(W, x1 * W + px))] = 1
    s = max(3.0, 0.004 * W); return np.clip(cv2.GaussianBlur(m, (0, 0), s) * 1.6 - 0.3, 0, 1)  # soft edge, full inside


def paste(old, new, m):
    """Align new to old, pull its large-area tones onto old's, blend under m. All on crops of the same size."""
    g = lambda x: cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 3)
    try:
        _, warp = cv2.findTransformECC(g(old), g(new), np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
        new = cv2.warpAffine(new, warp, (old.shape[1], old.shape[0]), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        shift = [round(float(warp[0, 2]), 2), round(float(warp[1, 2]), 2)]
    except cv2.error: shift = None
    lin = lambda x: (x.astype(np.float32) / 255) ** 2.2; low = lambda x: cv2.GaussianBlur(x, (0, 0), old.shape[1] / 30)
    o, n = lin(old), lin(new); n = n * np.clip(low(o) / np.maximum(low(n), 1e-4), 0.6, 1.6)
    out = o * (1 - m[..., None]) + n * m[..., None]
    return (np.clip(out, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8), shift


if __name__ == "__main__":
    cmd, sd = sys.argv[1], Path(sys.argv[2]); rd = sd / "plate/repair"; rd.mkdir(parents=True, exist_ok=True)
    src = sd / "plate/plate_hi_pre.jpg"; src = src if src.exists() else sd / "plate/plate_hi.jpg"
    plate = cv2.imread(str(src)); H, W = plate.shape[:2]
    if cmd == "make":
        name, boxes, text = sys.argv[3], [[float(v) for v in b.split(",")] for b in sys.argv[4].split(";")], sys.argv[5]; n = int(sys.argv[6]) if len(sys.argv) > 6 else 3
        a, b, w, h = plan(W, H, boxes); old = plate[b:b + h, a:a + w]; m = mask_for(W, H, boxes)[b:b + h, a:a + w]
        part = {"inline_data": {"mime_type": "image/jpeg", "data": __import__("base64").b64encode(cv2.imencode(".jpg", old, [cv2.IMWRITE_JPEG_QUALITY, 96])[1].tobytes()).decode()}}
        def one(i):
            try: data, _ = call([part, {"text": LEAD + text}])
            except Exception as e: return None, f"failed: {e}"
            new = cv2.resize(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_AREA)
            out, shift = paste(old, new, m); cv2.imwrite(str(rd / f"{name}_{i}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 96]); return out, shift
        with ThreadPoolExecutor(4) as ex: res = list(ex.map(one, range(n)))
        # Fine detail kept: energy above a 2 px blur inside the mask, new over old. Near 1 = no softening, no added sharpness.
        fine = lambda x: float((np.abs(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)) * m).sum())
        info = {"crop": [a, b, w, h], "boxes": boxes, "instruction": text, "candidates": [{"i": i, "shift": s, "fine_detail_ratio": round(fine(o) / fine(old), 3)} if o is not None else {"i": i, "error": s} for i, (o, s) in enumerate(res)]}
        (rd / f"{name}.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info["candidates"]))
        t = lambda x: cv2.resize(x, (960, 540), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(rd / f"{name}_sheet.jpg"), np.vstack([t(old)] + [t(o) for o, _ in res if o is not None]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    elif cmd == "apply":
        if not (sd / "plate/plate_hi_pre.jpg").exists(): cv2.imwrite(str(sd / "plate/plate_hi_pre.jpg"), plate, [cv2.IMWRITE_JPEG_QUALITY, 97])
        out = plate.copy(); mask = np.zeros((H, W), np.float32)
        for name, i in zip(sys.argv[3::2], sys.argv[4::2]):
            info = json.loads((rd / f"{name}.json").read_text()); a, b, w, h = info["crop"]
            m = mask_for(W, H, info["boxes"]); mc = m[b:b + h, a:a + w, None]       # under its own mask only, so repairs whose crops overlap do not undo each other
            out[b:b + h, a:a + w] = (out[b:b + h, a:a + w] * (1 - mc) + cv2.imread(str(rd / f"{name}_{i}.jpg")) * mc + 0.5).astype(np.uint8); mask = np.maximum(mask, m)
        cv2.imwrite(str(sd / "plate/plate_hi.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 97]); cv2.imwrite(str(sd / "plate/repair_mask.png"), (mask * 255).astype(np.uint8))
        print("applied", sys.argv[3:])
    elif cmd == "irregular":
        cur = cv2.imread(str(sd / "plate/plate_hi.jpg")); boxes = [[float(v) for v in b.split(",")] for b in sys.argv[3].split(";")]
        seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1; amount = float(sys.argv[5]) if len(sys.argv) > 5 else 0.012
        if not (sd / "plate/plate_hi_pre.jpg").exists(): cv2.imwrite(str(sd / "plate/plate_hi_pre.jpg"), cur, [cv2.IMWRITE_JPEG_QUALITY, 97])
        mp = sd / "plate/repair_mask.png"; mask = cv2.imread(str(mp), 0).astype(np.float32) / 255 if mp.exists() else np.zeros((H, W), np.float32)
        yy, xx = np.mgrid[:H, :W].astype(np.float32); dx = np.zeros((H, W), np.float32); dy = np.zeros((H, W), np.float32); peak = []
        for n, (x0, y0, x1, y1) in enumerate(boxes):
            rng = np.random.default_rng(seed * 1000 + n); a, b, c, d = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H); w, h = c - a, d - b
            grow = lambda g: cv2.resize(g.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            fx = grow(rng.standard_normal((3, 14))); fy = grow(rng.standard_normal((6, 2)))     # sideways: 14 across, 3 along; up/down: 2 across, 6 along
            edge = mask_for(W, H, [[x0, y0, x1, y1]], pad=0.0)[b:d, a:c]                        # nothing moves at the box's rim, where the grille meets the wall
            amp = amount * w; fx = fx / np.abs(fx).max() * amp * edge; fy = fy / np.abs(fy).max() * amp * 0.5 * edge
            dx[b:d, a:c] += fx; dy[b:d, a:c] += fy; mask = np.maximum(mask, mask_for(W, H, [[x0, y0, x1, y1]])); peak.append(round(float(amp), 1))
        out = cv2.remap(cur, xx + dx, yy + dy, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        cv2.imwrite(str(sd / "plate/plate_hi.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 97]); cv2.imwrite(str(mp), (mask * 255).astype(np.uint8))
        print("irregular", {"boxes": len(boxes), "largest_shift_px": peak})
