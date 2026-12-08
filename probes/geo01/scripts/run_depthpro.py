"""Apple Depth Pro (transformers port, apple/DepthPro-hf) on one image: colourised depth + focal."""
import json, sys, math, time
from pathlib import Path
import numpy as np, cv2, torch, matplotlib
from PIL import Image
from transformers import DepthProImageProcessorFast, DepthProForDepthEstimation

img_path, out = Path(sys.argv[1]), Path(sys.argv[2])
dev = torch.device("cuda:1")
proc = DepthProImageProcessorFast.from_pretrained("apple/DepthPro-hf")
model = DepthProForDepthEstimation.from_pretrained("apple/DepthPro-hf").to(dev).eval()
im = Image.open(img_path).convert("RGB")
W, H = im.size
inp = proc(images=im, return_tensors="pt").to(dev)
t0 = time.time()
with torch.no_grad():
    o = model(**inp)
t_inf = time.time() - t0
post = proc.post_process_depth_estimation(o, target_sizes=[(H, W)])[0]
print("post keys:", list(post.keys()))
depth = post["predicted_depth"].float().cpu().numpy()
fov = float(post["field_of_view"]); f_px = float(post["focal_length"])

lo, hi = np.percentile(depth, 0.5), np.percentile(depth, 99.5)
inv = (1 / np.clip(depth, lo, hi) - 1 / hi) / (1 / lo - 1 / hi)
col = (matplotlib.colormaps["turbo"](inv)[..., :3] * 255).astype(np.uint8)
cv2.imwrite(str(out / "depthpro_depth.png"), cv2.cvtColor(col, cv2.COLOR_RGB2BGR))
np.save(out / "depthpro_depth.npy", depth.astype(np.float32))

def lm(u, v, r=6):
    cx, cy = int(u * W), int(v * H); s = depth[cy - r:cy + r + 1, cx - r:cx + r + 1]
    return {"px": [cx, cy], "depth_m_median": round(float(np.median(s)), 2),
            "depth_m_min": round(float(s.min()), 2), "depth_m_max": round(float(s.max()), 2)}

LM = {"figure": (0.50, 0.60), "streetlamp_head": (0.48, 0.28), "lit_doorway": (0.62, 0.57), "far_house": (0.40, 0.40)}
res = {"model": "apple/DepthPro-hf (transformers)", "infer_s": round(t_inf, 2),
       "field_of_view_deg_as_returned": round(fov, 2), "focal_px_as_returned": round(f_px, 1),
       "fov_x_deg_from_focal_px": round(math.degrees(2 * math.atan(W / 2 / f_px)), 2),
       "focal_35mm_equiv_horizontal_mm": round(f_px / W * 36, 1),
       "focal_35mm_equiv_diagonal_mm": round(f_px * 43.2666 / math.hypot(W, H), 1),
       "depth_m": {"min": round(float(depth.min()), 2), "median": round(float(np.median(depth)), 2),
                   "p99": round(float(np.percentile(depth, 99)), 2), "max": round(float(depth.max()), 2)},
       "landmarks_window_13px": {k: lm(*v) for k, v in LM.items()}}
(out / "depthpro_result.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
