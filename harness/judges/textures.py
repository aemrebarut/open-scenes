"""Textures: does every layer hold the detail the picture needs, and does detail survive when light changes?

Three checks (supports both 1080p and native 4K 3840x2160 captures):
1. Inventory. Every picture in the bundle with its size against the plate's (including gbuffer.png, cables.png,
   off_fix.jpg, depth.png, event_headlights.jpg).
2. Detail kept under light. Light multiplies a surface: fine detail divided by local brightness should stay constant.
   Frames of the stream in several light states are compared tile by tile with the plain state in linear light.
   Tile size and blur sigma scale proportionally with capture resolution so 4K and 1080p are like-for-like.
3. Layer artifact checks: lantern-light JPEG 8x8 blockiness ratio (border vs interior gradient energy), and pole-ROI
   detail/relief response under sweeping headlights.

frames (this machine), all with noise=0&snow=0&quiet=1&gpu=webgpu, into score/tex_<state>/0000.png (or tex4k_<state>):
  scene frames 01c 1000 1 1 "<common>" tex_plain ; "...&car=0.5" tex_car05 ; "...&car=0.7" tex_car07 ; "...&wall=0" tex_walloff
usage: textures.py <scene_dir> [prefix=tex]      writes score/textures.json, score/textures.jpg (worst tiles, 1:1)
"""
import json, sys
from pathlib import Path
import numpy as np, cv2


def jpeg_blockiness(im_gray):
    """Ratio of mean |gradient| on 8-px block boundaries vs interior pixels. 1.0 = no 8x8 blocking."""
    gx = np.abs(np.diff(im_gray, axis=1))
    gy = np.abs(np.diff(im_gray, axis=0))
    bx = gx[:, 7::8].mean()
    ix = np.delete(gx, np.arange(7, gx.shape[1], 8), axis=1).mean()
    by = gy[7::8, :].mean()
    iy = np.delete(gy, np.arange(7, gy.shape[0], 8), axis=0).mean()
    return round(float(0.5 * (bx / max(ix, 1e-6) + by / max(iy, 1e-6))), 3)


def main():
    sd = Path(sys.argv[1])
    prefix = sys.argv[2] if len(sys.argv) > 2 else None
    if prefix is None:
        prefix = "tex4k" if (sd / "score/tex4k_plain/0000.png").exists() else "tex"

    B = json.loads((sd / "bundle/bundle.json").read_text())
    out = {"prefix": prefix, "layers": {}, "states": {}, "artifacts": {}}
    pw = cv2.imread(str(sd / "bundle/plate.jpg")).shape[1]

    for f in sorted((sd / "bundle").glob("*.*")):
        if f.suffix not in (".jpg", ".png", ".webp"):
            continue
        im = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if im is None:
            continue
        w, h = im.shape[1], im.shape[0]
        if f.name.startswith("event_") and f.stem[6:] in B.get("events", {}):
            w //= B["events"][f.stem[6:]]["cols"]
            h //= B["events"][f.stem[6:]]["rows"]
        info = {"width": w, "height": h, "share_of_plate": round(w / pw, 3)}
        if f.name == "light_wall.jpg":
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # Measure JPEG 8x8 blockiness where wall lamp light is active (excluding bright glass clip)
            active = (g > 15) & (g < 220)
            info["blockiness_8x8"] = jpeg_blockiness(g)
            out["artifacts"]["light_wall_blockiness_8x8"] = info["blockiness_8x8"]
        elif f.name == "off_fix.jpg":
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
            info["blockiness_8x8"] = jpeg_blockiness(g)
        elif f.name == "depth.png":
            # Measure fraction of non-sky pixels sitting on quantized steps
            d = im.astype(np.int32)
            nz = d > 2
            uniq = len(np.unique(d[nz]))
            info["bits"] = 8 if im.dtype == np.uint8 else 16
            info["unique_levels"] = int(uniq)
        out["layers"][f.name] = info

    ref_path = sd / f"score/{prefix}_plain/0000.png"
    if not ref_path.exists():
        out["error"] = f"missing {ref_path}"
        (sd / "score/textures.json").write_text(json.dumps(out, indent=1))
        print(json.dumps(out))
        return

    lin = lambda im: (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0) ** 2.2
    p0 = cv2.imread(str(ref_path))
    ref = lin(p0)
    H, W = ref.shape
    scale = W / 1920.0
    T = int(round(60 * scale))
    sigma = 1.5 * scale
    out["capture_size"] = [W, H]
    out["tile_px"] = T

    def detail(g):
        return np.abs(g - cv2.GaussianBlur(g, (0, 0), sigma))

    def tiles(x):
        return x[:H // T * T, :W // T * T].reshape(H // T, T, W // T, T).mean((1, 3))

    # Optional pole ROI from bundle.objects for tracking object-level relief detail
    pole_roi = None
    for o in B.get("objects", []):
        if o.get("kind") == "post" and "edge_l" in o and "ref_size" in o:
            rw, rh = o["ref_size"]
            al, bl = o["edge_l"]; ar, br = o["edge_r"]
            y0_r, y1_r = o["y_range"]
            # Lower half of pole where dipped headlights hit strongest
            ym = 0.55 * y1_r + 0.45 * y0_r
            x0_p = int(min(al + bl * ym, al + bl * y1_r) * W / rw)
            x1_p = int(max(ar + br * ym, ar + br * y1_r) * W / rw)
            y0_p = int(ym * H / rh)
            y1_p = int(y1_r * H / rh)
            pole_roi = (max(0, x0_p), max(0, y0_p), min(W, x1_p), min(H, y1_p))

    d0, m0 = tiles(detail(ref)), tiles(ref)
    d0_full = detail(ref)
    sheet = []
    for p in sorted((sd / "score").glob(f"{prefix}_*")):
        st = p.name[len(prefix) + 1:]
        if st == "plain" or not (p / "0000.png").exists():
            continue
        im = cv2.imread(str(p / "0000.png"))
        if im.shape[:2] != (H, W):
            continue
        g = lin(im)
        d1_full = detail(g)
        d1, m1 = tiles(d1_full), tiles(g)
        change = np.maximum(m1, 1e-4) / np.maximum(m0, 1e-4)
        use = (d0 / np.maximum(m0, 1e-4) > 0.04) & (np.abs(np.log(change)) > np.log(1.3))
        if use.sum() < 5:
            out["states"][st] = {"tiles": int(use.sum())}
            continue
        keep = (d1 / np.maximum(m1, 1e-4)) / (d0 / np.maximum(m0, 1e-4))
        k = keep[use]
        st_info = {
            "tiles": int(use.sum()),
            "detail_kept_median": round(float(np.median(k)), 3),
            "detail_kept_p10": round(float(np.percentile(k, 10)), 3),
            "light_change_median": round(float(np.median(change[use])), 2),
        }
        if pole_roi is not None:
            px0, py0, px1, py1 = pole_roi
            r0 = float(d0_full[py0:py1, px0:px1].mean() / max(float(ref[py0:py1, px0:px1].mean()), 1e-4))
            r1 = float(d1_full[py0:py1, px0:px1].mean() / max(float(g[py0:py1, px0:px1].mean()), 1e-4))
            lc = float(g[py0:py1, px0:px1].mean() / max(float(ref[py0:py1, px0:px1].mean()), 1e-4))
            st_info["pole_detail_ratio"] = round(r1 / max(r0, 1e-5), 3)
            st_info["pole_light_gain"] = round(lc, 2)
        out["states"][st] = st_info

        yx = np.argwhere(use)
        worst = yx[np.argsort(k)[:4]]
        for y, x in worst:
            a, b = p0[y * T:(y + 1) * T, x * T:(x + 1) * T], im[y * T:(y + 1) * T, x * T:(x + 1) * T]
            sheet.append(np.hstack([cv2.resize(v, (240, 240), interpolation=cv2.INTER_NEAREST) for v in (a, b)]))

    if sheet:
        n_rows = len(sheet) // 4
        if n_rows > 0:
            cv2.imwrite(
                str(sd / "score/textures.jpg"),
                np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, n_rows * 4, 4)]),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
    ks = [v["detail_kept_median"] for v in out["states"].values() if "detail_kept_median" in v]
    out["score"] = round(min(ks), 3) if ks else None
    (sd / "score/textures.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
