"""Apple Depth Pro 2 (apple/DepthPro2-<size>) on one image: metric depth, focal, and a comparison strip
against the earlier Depth Pro 1 and MoGe-2 outputs in the same folder.
usage: run_depthpro2.py <image> <out_dir> [size=H] [cuda index=1]"""
import json, sys, math, time
from functools import partial
from pathlib import Path
import numpy as np, cv2, torch, matplotlib
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor
from depth_pro_2.network.fov import FOVEstimator

img_path, out = Path(sys.argv[1]), Path(sys.argv[2])
size = sys.argv[3] if len(sys.argv) > 3 else "H"
dev = torch.device(f"cuda:{sys.argv[4] if len(sys.argv) > 4 else 1}")

t0 = time.time()
model = DepthPro2.from_pretrained(f"apple/DepthPro2-{size}", precision=torch.bfloat16)
model.fov = FOVEstimator(torch.bfloat16)
model.fov.load_state_dict(load_file(hf_hub_download("apple/DepthPro2-focal", "model.safetensors")))
model = model.to(dev).eval()
t_load = time.time() - t0

image, f_exif = load_rgb(str(img_path))
x = partial(to_normalized_tensor, device=dev)(image)
torch.cuda.reset_peak_memory_stats(dev)
t0 = time.time()
with torch.no_grad():
    pred = model.infer(x, f_px=f_exif)
torch.cuda.synchronize(dev)
t_inf = time.time() - t0
print("prediction keys:", {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in pred.items()})

depth = pred["depth"].float().squeeze().cpu().numpy()
H, W = depth.shape
f_px = next((float(torch.as_tensor(pred[k]).float().flatten()[0]) for k in ("focallength_px", "focal_length_px", "f_px", "focal_length", "focal") if k in pred and pred[k] is not None), None)
np.save(out / f"depthpro2{size}_depth.npy", depth.astype(np.float32))

fin = np.isfinite(depth)

def colour(d, lo, hi):
    ok = np.isfinite(d)
    inv = (1 / np.clip(np.where(ok, d, hi), lo, hi) - 1 / hi) / (1 / lo - 1 / hi)
    c = (matplotlib.colormaps["turbo"](inv)[..., :3] * 255).astype(np.uint8)
    c[~ok] = 0
    return c

lo, hi = np.percentile(depth[fin], 0.5), np.percentile(depth[fin], 99.5)
cv2.imwrite(str(out / f"depthpro2{size}_depth.png"), cv2.cvtColor(colour(depth, lo, hi), cv2.COLOR_RGB2BGR))

def lm(u, v, r=6):
    cx, cy = int(u * W), int(v * H); s = depth[cy - r:cy + r + 1, cx - r:cx + r + 1]; s = s[np.isfinite(s)]
    return {"px": [cx, cy], "depth_m_median": round(float(np.median(s)), 2) if s.size else None}

LM = {"figure": (0.50, 0.60), "streetlamp_head": (0.474, 0.255), "lit_doorway": (0.62, 0.57), "far_house": (0.40, 0.40)}
res = {"model": f"apple/DepthPro2-{size}", "load_s": round(t_load, 1), "infer_s": round(t_inf, 2),
       "peak_vram_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2), "focal_px_exif": f_exif, "focal_px": f_px,
       "fov_x_deg": round(math.degrees(2 * math.atan(W / 2 / f_px)), 2) if f_px else None,
       "focal_35mm_equiv_horizontal_mm": round(f_px / W * 36, 1) if f_px else None,
       "infinite_fraction": round(float((~fin).mean()), 4),
       "depth_m": {"min": round(float(depth[fin].min()), 2), "median": round(float(np.median(depth[fin])), 2),
                   "p99": round(float(np.percentile(depth[fin], 99)), 2), "max": round(float(depth[fin].max()), 2)},
       "landmarks_window_13px": {k: lm(*v) for k, v in LM.items()}}

# Comparison: each model's depth, each normalised to its own range (shape, not scale), then two crops:
# the wires at the top, and the figure with the lamp post.
others = {}
if (out / "depthpro_depth.npy").exists(): others["Depth Pro 1"] = np.load(out / "depthpro_depth.npy")
if (out / "moge_raw.npz").exists():
    z = np.load(out / "moge_raw.npz")
    k = "depth" if "depth" in z.files else z.files[0]
    d = z[k].astype(np.float32); m = z["mask"].astype(bool) if "mask" in z.files else np.isfinite(d)
    others["MoGe-2"] = np.where(m, d, np.inf)
    # Scale ratio against MoGe-2 over pixels both call valid.
    both = m & fin
    res["median_ratio_to_moge2"] = round(float(np.median(depth[both] / d[both])), 3)
if "Depth Pro 1" in others:
    res["median_ratio_to_depthpro1"] = round(float(np.median(depth[fin] / others["Depth Pro 1"][fin])), 3)
maps = {**others, f"Depth Pro 2 ({size})": depth}
rgb = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
CROPS = {"whole frame": (0, 0, 1, 1), "wires": (0.15, 0.0, 0.70, 0.22), "figure and lamp": (0.38, 0.22, 0.66, 0.70)}
rows = []
for cname, (x0, y0, x1, y1) in CROPS.items():
    xs, ys = slice(int(x0 * W), int(x1 * W)), slice(int(y0 * H), int(y1 * H))
    tiles = [("photograph (brightened)", np.clip(rgb[ys, xs].astype(np.float32) * 2.2, 0, 255).astype(np.uint8))]
    for name, d in maps.items():
        c = d[ys, xs]; ok = np.isfinite(c)
        l, h = np.percentile(c[ok], 1), np.percentile(c[ok], 99)
        tiles.append((name, colour(c, l, h)))
    th = 520
    row = []
    for name, t in tiles:
        t = cv2.resize(t, (int(t.shape[1] * th / t.shape[0]), th), interpolation=cv2.INTER_AREA)
        t = cv2.copyMakeBorder(t, 34, 0, 0, 8, cv2.BORDER_CONSTANT, value=(17, 17, 17))
        cv2.putText(t, f"{cname}: {name}", (4, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        row.append(t)
    rows.append(np.hstack(row))
wmax = max(r.shape[1] for r in rows)
rows = [cv2.resize(r, (2400, int(r.shape[0] * 2400 / r.shape[1])), interpolation=cv2.INTER_AREA) for r in rows]
cv2.imwrite(str(out / f"compare_depthpro2{size}.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))

(out / f"depthpro2{size}_result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
