"""Camera judge: do frames of the stream have the statistics of pictures that came out of real cameras at night?

Measures things a viewer feels but cannot name (how noise grows with brightness, how noise is correlated between
neighbouring pixels, how much colour noise, how energy falls with spatial frequency, how sharp edges are, where
black sits) on every real reference photograph, and places the stream's frames inside or outside that spread.
It does not know what the picture shows. Lower score is better; 0 would be the middle of the real spread.

usage: camera.py <scene_dir> [frames_subdir=frames]   reads refs/real_night/*.jpg and <scene>/score/<sub>/*.png
writes <scene>/score/camera.json and prints it as one line
"""
import sys, json, glob
from pathlib import Path
import numpy as np, cv2

W = 1920

def features(path):
    im = cv2.imread(str(path))
    if im is None: return None
    h, w = im.shape[:2]; im = cv2.resize(im, (W, int(h * W / w)), interpolation=cv2.INTER_AREA).astype(np.float32)
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb); Y = ycc[..., 0]
    den = cv2.GaussianBlur(Y, (0, 0), 2.0); res = Y - den
    gx, gy = cv2.Sobel(den, cv2.CV_32F, 1, 0), cv2.Sobel(den, cv2.CV_32F, 0, 1); grad = np.hypot(gx, gy)
    flat = grad < np.percentile(grad, 35)                      # the calmest third of the frame
    f = {}
    for name, lo, hi in (("dark", 4, 40), ("mid", 40, 110), ("bright", 110, 230)):
        m = flat & (den >= lo) & (den < hi)
        f[f"noise_{name}"] = float(res[m].std()) if m.sum() > 4000 else np.nan
    m = flat & (den > 4) & (den < 230)
    var = float((res[m] ** 2).mean()) + 1e-9
    f["noise_corr_x1"] = float((res[:, 1:] * res[:, :-1])[m[:, 1:] & m[:, :-1]].mean() / var)
    f["noise_corr_x2"] = float((res[:, 2:] * res[:, :-2])[m[:, 2:] & m[:, :-2]].mean() / var)
    f["noise_corr_y1"] = float((res[1:] * res[:-1])[m[1:] & m[:-1]].mean() / var)       # down the frame too: denoisers and codecs are not the same both ways
    f["noise_corr_y2"] = float((res[2:] * res[:-2])[m[2:] & m[:-2]].mean() / var)
    cres = ycc[..., 1] - cv2.GaussianBlur(ycc[..., 1], (0, 0), 2.0)
    f["chroma_noise_ratio"] = float(cres[m].std() / (res[m].std() + 1e-6))
    bres = ycc[..., 2] - cv2.GaussianBlur(ycc[..., 2], (0, 0), 2.0)                     # the other colour channel (OpenCV's YCrCb: 1 is Cr, 2 is Cb), the one a blue dusk lives in
    f["chroma_b_noise_ratio"] = float(bres[m].std() / (res[m].std() + 1e-6))
    # Radially averaged power spectrum of the centre crop.
    c = Y[Y.shape[0] // 2 - 384:Y.shape[0] // 2 + 384, W // 2 - 384:W // 2 + 384]
    win = np.outer(np.hanning(768), np.hanning(768)); P = np.abs(np.fft.fftshift(np.fft.fft2((c - c.mean()) * win))) ** 2
    yy, xx = np.mgrid[:768, :768] - 384; rr = np.hypot(yy, xx) / 768
    band = lambda a, b: float(P[(rr >= a) & (rr < b)].mean())
    fr = np.array([0.02, 0.04, 0.08, 0.16, 0.32]); pw = np.array([band(a, a * 2) for a in fr])
    f["spectrum_slope"] = float(np.polyfit(np.log(fr), np.log(pw + 1e-9), 1)[0])
    f["high_freq_share"] = float(np.log10(band(0.25, 0.5) / band(0.03, 0.12) + 1e-12))
    rng = cv2.dilate(den, np.ones((9, 9))) - cv2.erode(den, np.ones((9, 9)))
    strong = rng > np.percentile(rng, 90)
    f["edge_sharpness"] = float(np.percentile(grad[strong], 90) / (np.percentile(rng[strong], 90) + 1e-6))
    f["black_level"] = float(np.percentile(Y, 1)); f["white_level"] = float(np.percentile(Y, 99.9))
    f["mean_luma"] = float(Y.mean())
    hsv = cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_BGR2HSV); f["saturation_p95"] = float(np.percentile(hsv[..., 1], 95))
    return f

if __name__ == "__main__":
    sd = Path(sys.argv[1]); sub = sys.argv[2] if len(sys.argv) > 2 else "frames"
    root = Path(__file__).resolve().parents[2]
    real = [x for x in (features(p) for p in sorted(glob.glob(str(root / "refs/real_night/*.jpg")))) if x]
    ours = [x for x in (features(p) for p in sorted(glob.glob(str(sd / "score" / sub / "*.png")))[:4]) if x]
    out = {"judge": "camera", "real_n": len(real), "frames_n": len(ours), "features": {}}
    zs = []
    for k in real[0]:
        r = np.array([x[k] for x in real], np.float64); r = r[np.isfinite(r)]
        o = np.nanmean([x[k] for x in ours]); med = np.median(r); spread = max(1.4826 * np.median(np.abs(r - med)), (np.percentile(r, 90) - np.percentile(r, 10)) / 2.56, 0.02 * abs(med), 1e-6)
        z = (o - med) / spread
        if np.isfinite(z): zs.append(min(abs(z), 6))                                    # a feature that could not be measured is left out and named, not scored as perfect
        else: out.setdefault("not_measured", []).append(k)
        out["features"][k] = {"ours": round(float(o), 3), "real_median": round(float(med), 3), "real_p10_p90": [round(float(np.percentile(r, 10)), 3), round(float(np.percentile(r, 90)), 3)], "z": round(float(z), 2)}
    out["score"] = round(float(np.mean(zs)), 3); out["outside"] = sorted([k for k, v in out["features"].items() if abs(v["z"]) > 2.5])
    (sd / "score").mkdir(exist_ok=True); (sd / "score/camera.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"judge": "camera", "score": out["score"], "outside": out["outside"], "z": {k: v["z"] for k, v in out["features"].items()}}))
