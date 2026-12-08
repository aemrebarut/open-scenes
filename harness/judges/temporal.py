"""Temporal judge: frames of the stream captured at known times.
  score/frames/      consecutive frames (1/30 s apart): is the noise new each frame, is anything frozen that should not be
  score/frames_long/ frames seconds apart: does the scene itself change (fog, lamps), and by how much, where

usage: temporal.py <scene_dir>   writes <scene>/score/temporal.json and prints it as one line
"""
import sys, json, glob
from pathlib import Path
import numpy as np, cv2

def load(d):
    fs = sorted(glob.glob(str(d / "*.png")))
    return [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2GRAY).astype(np.float32) for f in fs]

sd = Path(sys.argv[1]); out = {"judge": "temporal"}
short = load(sd / "score/frames")
if len(short) >= 3:
    # Differences of separate frame pairs share nothing but repeated noise: (f0 - f1) against (f2 - f3) and so on.
    hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 3)            # the lamps and fog change whole areas; noise is per pixel
    dif = [hp(short[i] - short[i + 1]) for i in range(0, len(short) - 1, 2)]
    cor = [float(np.corrcoef(dif[i].ravel(), dif[i + 1].ravel())[0, 1]) for i in range(len(dif) - 1)]
    mean = np.mean(short, 0); temporal_sd = np.std(short, 0)
    static_res = mean - cv2.GaussianBlur(mean, (0, 0), 2)       # what survives averaging: detail, and any baked pattern
    out["noise_frame_to_frame_corr"] = round(float(np.mean(cor)), 3) if np.isfinite(np.mean(cor)) else 1.0   # identical frames count as fully repeated      # fresh noise every frame: about 0
    out["temporal_noise_sd"] = round(float(np.median(temporal_sd)), 3)    # per-pixel flicker of the noise, 8-bit units
    out["frame_mean_jitter"] = round(float(np.std([f.mean() for f in short])), 4)
if (sd / "score/frames_long").exists():
    long = load(sd / "score/frames_long")
    if len(long) >= 3:
        blur = [cv2.GaussianBlur(f, (0, 0), 6) for f in long]            # ignore noise: only what really changed
        d = np.std(blur, 0)
        out["scene_change_sd_median"] = round(float(np.median(d)), 3)
        out["scene_change_sd_p99"] = round(float(np.percentile(d, 99)), 3)
        out["moving_area_share"] = round(float((d > 1.0).mean()), 3)      # share of the frame that changes by more than 1/255
        step = [float(np.abs(blur[i + 1] - blur[i]).mean()) for i in range(len(blur) - 1)]
        out["step_change_mean"] = round(float(np.mean(step)), 3)
        cv2.imwrite(str(sd / "score/temporal_change.jpg"), np.clip(d * 40, 0, 255).astype(np.uint8))
(sd / "score/temporal.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
